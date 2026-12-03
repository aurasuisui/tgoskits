use alloc::{boxed::Box, collections::VecDeque, sync::Arc, vec, vec::Vec};
use std::sync::Mutex as StdMutex;

use ax_sync::{RawSpinLock, RawSpinRwLock};
use axpoll::{IoEvents, Pollable};
use smoltcp::{
    iface::{Config, Interface, PollIngressSingleResult, PollResult, SocketHandle, SocketSet},
    socket::udp,
    time::Instant,
    wire::{HardwareAddress, IpAddress, IpEndpoint, IpProtocol, Ipv4Address, Ipv4Cidr},
};

use super::*;
use crate::{
    IpCmsg, RecvFlags, RecvOptions, SOCKET_SET, Shutdown, SocketAddrEx, SocketOps,
    config::InterfaceId,
    consts::{
        RAW_RX_BUF_LEN, TCP_RX_BUF_LEN, UDP_RX_BUF_DEFAULT, UDP_RX_BUF_MAX_REQ, UDP_RX_BUF_MIN,
        UDP_RX_PACKET_OVERHEAD, UDP_TX_BUF_LEN,
    },
    device::{
        EthernetDevice, EthernetFramePort, NetDeviceError, NetDeviceResult, ProtocolEthernetFrame,
    },
    ip_tos::{EgressIpTosKey, clear_egress_ip_tos, set_egress_ip_tos},
    options::{Configurable, GetSocketOption, SetSocketOption},
    raw::{IpProtocol as RawIpProtocol, IpVersion as RawIpVersion, RawSocket},
    router::{RouteTable, Router},
    tcp::TcpSocket,
};

const MAGIC: u32 = 0x5544_5031; // b"UDP1"
const SENDER_IP: Ipv4Address = Ipv4Address::new(10, 0, 0, 2);
const RECEIVER_IP: Ipv4Address = Ipv4Address::new(10, 0, 0, 3);
const TEST_IF_ID: InterfaceId = InterfaceId::new(2);

static UDP_RCVBUF_TEST_LOCK: StdMutex<()> = StdMutex::new(());

#[derive(Default)]
struct Wire {
    frames: VecDeque<ProtocolEthernetFrame>,
}

struct FifoPort {
    mac: [u8; 6],
    rx: Arc<RawSpinLock<Wire>>,
    tx: Arc<RawSpinLock<Wire>>,
}

impl EthernetFramePort for FifoPort {
    fn device_name(&self) -> &str {
        "udp-rcvbuf-test"
    }

    fn mac_address(&self) -> [u8; 6] {
        self.mac
    }

    fn transmit(&mut self, frame: &ProtocolEthernetFrame) -> NetDeviceResult {
        // Preserve strict FIFO wire ordering (unlike router.rs fragment-reorder test).
        self.tx.lock_irqsave().frames.push_back(frame.clone());
        Ok(())
    }

    fn receive(&mut self) -> NetDeviceResult<ProtocolEthernetFrame> {
        self.rx
            .lock_irqsave()
            .frames
            .pop_front()
            .ok_or(NetDeviceError::Again)
    }
}

struct SenderEndpoint {
    router: Router,
    iface: Interface,
    sockets: SocketSet<'static>,
    handle: SocketHandle,
}

impl SenderEndpoint {
    fn new(rx: Arc<RawSpinLock<Wire>>, tx: Arc<RawSpinLock<Wire>>, src_port: u16) -> Self {
        let ip = Ipv4Cidr::new(SENDER_IP, 24);
        let port = FifoPort {
            mac: [2, 0, 0, 0, 0, 2],
            rx,
            tx,
        };
        let mut router = Router::new(Arc::new(RawSpinRwLock::new(RouteTable::new())));
        let dev = router.add_device(
            TEST_IF_ID,
            Box::new(EthernetDevice::new(
                TEST_IF_ID,
                "udp-rcvbuf-sender".into(),
                Box::new(port),
                Some(ip),
            )),
        );
        router.set_ipv4_config(dev, TEST_IF_ID, 0, Some(ip), None);
        let mut iface =
            Interface::new(Config::new(HardwareAddress::Ip), &mut router, Instant::ZERO);
        iface.update_ip_addrs(|addrs| addrs.push(ip.into()).unwrap());

        let mut sockets = SocketSet::new(vec![]);
        let mut sock = udp::Socket::new(
            udp::PacketBuffer::new(
                vec![udp::PacketMetadata::EMPTY; 16],
                vec![0; UDP_RX_BUF_DEFAULT],
            ),
            udp::PacketBuffer::new(
                vec![udp::PacketMetadata::EMPTY; 256],
                vec![0; UDP_TX_BUF_LEN],
            ),
        );
        sock.bind((SENDER_IP, src_port)).unwrap();
        let handle = sockets.add(sock);
        Self {
            router,
            iface,
            sockets,
            handle,
        }
    }

    fn add_extra_sender(&mut self, src_port: u16) -> SocketHandle {
        let mut sock = udp::Socket::new(
            udp::PacketBuffer::new(vec![udp::PacketMetadata::EMPTY; 4], vec![0; 1024]),
            udp::PacketBuffer::new(
                vec![udp::PacketMetadata::EMPTY; 16],
                vec![0; UDP_TX_BUF_LEN],
            ),
        );
        sock.bind((SENDER_IP, src_port)).unwrap();
        self.sockets.add(sock)
    }

    fn poll(&mut self, ts: Instant) -> bool {
        let rx_moved = self.router.poll(ts, &mut self.sockets, |_, _| {});
        let changed = self.iface.poll(ts, &mut self.router, &mut self.sockets)
            == PollResult::SocketStateChanged;
        let dispatched = self.router.dispatch(ts, &mut self.sockets);
        rx_moved || changed || dispatched
    }

    fn can_send(&self, handle: SocketHandle) -> bool {
        self.sockets.get::<udp::Socket>(handle).can_send()
    }

    fn send_queue_total(&self) -> usize {
        self.sockets
            .iter()
            .filter_map(|(_, s)| match s {
                smoltcp::socket::Socket::Udp(u) => Some(u.send_queue()),
                _ => None,
            })
            .sum()
    }

    fn send_slice(
        &mut self,
        handle: SocketHandle,
        payload: &[u8],
        dst_port: u16,
    ) -> Result<(), udp::SendError> {
        let remote = IpEndpoint::new(IpAddress::Ipv4(RECEIVER_IP), dst_port);
        self.sockets
            .get_mut::<udp::Socket>(handle)
            .send_slice(payload, udp::UdpMetadata::from(remote))
    }
}

struct ReceiverEndpoint {
    router: Router,
    iface: Interface,
}

impl ReceiverEndpoint {
    fn new(rx: Arc<RawSpinLock<Wire>>, tx: Arc<RawSpinLock<Wire>>) -> Self {
        let ip = Ipv4Cidr::new(RECEIVER_IP, 24);
        let port = FifoPort {
            mac: [2, 0, 0, 0, 0, 3],
            rx,
            tx,
        };
        let mut router = Router::new(Arc::new(RawSpinRwLock::new(RouteTable::new())));
        let dev = router.add_device(
            TEST_IF_ID,
            Box::new(EthernetDevice::new(
                TEST_IF_ID,
                "udp-rcvbuf-receiver".into(),
                Box::new(port),
                Some(ip),
            )),
        );
        router.set_ipv4_config(dev, TEST_IF_ID, 0, Some(ip), None);
        let mut iface =
            Interface::new(Config::new(HardwareAddress::Ip), &mut router, Instant::ZERO);
        iface.update_ip_addrs(|addrs| addrs.push(ip.into()).unwrap());
        Self { router, iface }
    }

    /// Processes only ingress packets destined for `RECEIVER_IP` into global `SOCKET_SET`
    /// without invoking `poll_egress` on unrelated sockets belonging to other parallel tests.
    fn poll_ingress(&mut self, ts: Instant) -> bool {
        let mut sockets = SOCKET_SET.inner.lock();
        let rx_moved = self.router.poll(ts, &mut sockets, |_, _| {});
        let mut ingress_work = false;
        loop {
            match self
                .iface
                .poll_ingress_single(ts, &mut self.router, &mut sockets)
            {
                PollIngressSingleResult::None => break,
                PollIngressSingleResult::PacketProcessed
                | PollIngressSingleResult::SocketStateChanged => {
                    ingress_work = true;
                }
            }
        }
        let dispatched = self.router.dispatch(ts, &mut sockets);
        rx_moved || ingress_work || dispatched
    }
}

struct TestLink {
    sender: SenderEndpoint,
    receiver: ReceiverEndpoint,
    outbound: Arc<RawSpinLock<Wire>>,
    inbound: Arc<RawSpinLock<Wire>>,
    tick_ms: i64,
}

impl TestLink {
    fn new(src_port: u16) -> Self {
        let outbound = Arc::new(RawSpinLock::new(Wire::default()));
        let inbound = Arc::new(RawSpinLock::new(Wire::default()));
        let sender = SenderEndpoint::new(Arc::clone(&inbound), Arc::clone(&outbound), src_port);
        let receiver = ReceiverEndpoint::new(Arc::clone(&outbound), Arc::clone(&inbound));
        Self {
            sender,
            receiver,
            outbound,
            inbound,
            tick_ms: 0,
        }
    }

    fn step_until_idle(&mut self) {
        let mut quiet = 0;
        for _ in 0..4096 {
            let ts = Instant::from_millis(self.tick_ms);
            self.tick_ms += 1;
            let s = self.sender.poll(ts);
            let r = self.receiver.poll_ingress(ts);
            let wires_empty = self.outbound.lock_irqsave().frames.is_empty()
                && self.inbound.lock_irqsave().frames.is_empty();
            if !s && !r && wires_empty && self.sender.send_queue_total() == 0 {
                quiet += 1;
                if quiet >= 2 {
                    return;
                }
            } else {
                quiet = 0;
            }
        }
        panic!("in-memory Ethernet link did not become idle");
    }

    fn send_one_from(&mut self, handle: SocketHandle, dst_port: u16, payload: &[u8]) {
        let mut sent = false;
        for _ in 0..256 {
            if self.sender.can_send(handle) {
                match self.sender.send_slice(handle, payload, dst_port) {
                    Ok(()) => {
                        sent = true;
                        break;
                    }
                    Err(udp::SendError::BufferFull) => {}
                    Err(err) => panic!("unexpected sender send error: {err:?}"),
                }
            }
            let ts = Instant::from_millis(self.tick_ms);
            self.tick_ms += 1;
            self.sender.poll(ts);
            self.receiver.poll_ingress(ts);
        }
        assert!(
            sent,
            "sender failed to enqueue packet len={}",
            payload.len()
        );
    }

    /// Sends `count` numbered datagrams of `payload_len` bytes, pumping the wire
    /// during sending while the receiver NEVER calls `try_recv()`.
    fn send_numbered_batch(
        &mut self,
        dst_port: u16,
        start_seq: u32,
        count: u32,
        payload_len: usize,
    ) {
        let handle = self.sender.handle;
        for offset in 0..count {
            let seq = start_seq + offset;
            let payload = make_numbered_payload(seq, payload_len);
            self.send_one_from(handle, dst_port, &payload);
            // Pump frequently so neither router 64-slot rings nor ARP pending queue ever drops.
            if (offset + 1) % 4 == 0 {
                self.step_until_idle();
            }
        }
        self.step_until_idle();
        self.assert_zero_link_drops();
    }

    fn send_raw_batch(&mut self, dst_port: u16, count: usize, payload: &[u8]) {
        let handle = self.sender.handle;
        for i in 0..count {
            self.send_one_from(handle, dst_port, payload);
            if (i + 1) % 4 == 0 {
                self.step_until_idle();
            }
        }
        self.step_until_idle();
        self.assert_zero_link_drops();
    }

    fn assert_zero_link_drops(&self) {
        let s_stats = &self.sender.router.net_dev_stats()[0];
        let r_stats = &self.receiver.router.net_dev_stats()[0];
        assert_eq!(s_stats.tx_dropped, 0, "sender NIC dropped TX frames");
        assert_eq!(s_stats.tx_errors, 0, "sender NIC TX errors");
        assert_eq!(
            r_stats.rx_dropped, 0,
            "receiver Router/NIC dropped RX frames"
        );
        assert_eq!(r_stats.rx_errors, 0, "receiver Router/NIC RX errors");
    }
}

fn make_numbered_payload(seq: u32, len: usize) -> Vec<u8> {
    assert!(len >= 12);
    let mut buf = vec![0u8; len];
    buf[0..4].copy_from_slice(&seq.to_be_bytes());
    buf[4..8].copy_from_slice(&MAGIC.to_be_bytes());
    for (idx, byte) in buf[8..len - 4].iter_mut().enumerate() {
        *byte = ((seq as usize + idx + 8) & 0xff) as u8;
    }
    buf[len - 4..len].copy_from_slice(&(!seq).to_be_bytes());
    buf
}

fn verify_numbered_payload(buf: &[u8], expected_len: usize) -> u32 {
    assert_eq!(
        buf.len(),
        expected_len,
        "unexpected datagram payload length"
    );
    let seq = u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]);
    let magic = u32::from_be_bytes([buf[4], buf[5], buf[6], buf[7]]);
    assert_eq!(magic, MAGIC, "corrupted magic for seq={seq}");
    for (idx, &byte) in buf[8..expected_len - 4].iter().enumerate() {
        let expected = ((seq as usize + idx + 8) & 0xff) as u8;
        assert_eq!(
            byte,
            expected,
            "corrupted body at byte {} for seq={seq}",
            idx + 8
        );
    }
    let trailer = u32::from_be_bytes([
        buf[expected_len - 4],
        buf[expected_len - 3],
        buf[expected_len - 2],
        buf[expected_len - 1],
    ]);
    assert_eq!(trailer, !seq, "corrupted trailer for seq={seq}");
    seq
}

fn bind_udp_for_test(sock: &UdpSocket, port: u16) {
    let ep = IpEndpoint::new(IpAddress::Ipv4(RECEIVER_IP), port);
    sock.with_smol_socket(|s| s.bind(ep).unwrap());
    SOCKET_SET
        .udp_bind(sock.handle, ep.addr, ep.port, false, false)
        .unwrap();
    *sock.local_addr.lock() = Some(ep);
}

fn get_rcvbuf(sock: &UdpSocket) -> usize {
    let mut val = 0usize;
    sock.get_option(GetSocketOption::ReceiveBuffer(&mut val))
        .unwrap();
    val
}

fn set_rcvbuf(sock: &UdpSocket, size: usize) {
    sock.set_option(SetSocketOption::ReceiveBuffer(&size))
        .unwrap();
}

fn rx_used(sock: &UdpSocket) -> usize {
    sock.with_smol_socket(|s| s.rx_buffer_used())
}

fn drain_numbered(sock: &UdpSocket, expected_len: usize) -> (usize, usize, Vec<u32>) {
    let mut seqs = Vec::new();
    let mut total_bytes = 0usize;
    let mut buf = vec![0u8; expected_len.max(64)];
    loop {
        let mut from = SocketAddrEx::Ip((core::net::Ipv4Addr::UNSPECIFIED, 0).into());
        let mut opts = RecvOptions {
            from: Some(&mut from),
            flags: RecvFlags::DONTWAIT,
            ..RecvOptions::default()
        };
        match sock.try_recv(&mut buf[..], &mut opts) {
            Ok(n) => {
                let seq = verify_numbered_payload(&buf[..n], expected_len);
                seqs.push(seq);
                total_bytes += n;
            }
            Err(NetError::WouldBlock) => break,
            Err(err) => panic!("unexpected try_recv error: {err:?}"),
        }
    }
    (seqs.len(), total_bytes, seqs)
}

fn assert_contiguous_seqs(seqs: &[u32], start: u32, count: usize) {
    assert_eq!(seqs.len(), count);
    for (idx, &seq) in seqs.iter().enumerate() {
        assert_eq!(
            seq,
            start + idx as u32,
            "out-of-order or missing packet at index {idx}"
        );
    }
}

#[test]
fn effective_rcvbuf_clamps_and_doubles_like_linux() {
    let _guard = UDP_RCVBUF_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    let sock = UdpSocket::new();
    assert_eq!(get_rcvbuf(&sock), UDP_RX_BUF_DEFAULT);
    assert_eq!(UDP_RX_BUF_DEFAULT, 65536);

    let cases = [
        (0usize, UDP_RX_BUF_MIN),
        (1, UDP_RX_BUF_MIN),
        (1152, UDP_RX_BUF_MIN),
        (1153, 2306),
        (4096, 8192),
        (8 * 1024, 16 * 1024),
        (64 * 1024, 128 * 1024),
        (128 * 1024, 256 * 1024),
        (UDP_RX_BUF_MAX_REQ, UDP_RX_BUF_MAX_REQ * 2),
        (UDP_RX_BUF_MAX_REQ + 1, UDP_RX_BUF_MAX_REQ * 2),
        (UDP_RX_BUF_MAX_REQ * 2, UDP_RX_BUF_MAX_REQ * 2),
        (u32::MAX as usize, UDP_RX_BUF_MAX_REQ * 2),
        (usize::MAX, UDP_RX_BUF_MAX_REQ * 2),
    ];

    for (req, expected) in cases {
        assert_eq!(effective_udp_rx_buf_size(req), expected);
        set_rcvbuf(&sock, req);
        assert_eq!(
            get_rcvbuf(&sock),
            expected,
            "SO_RCVBUF readback mismatch for req={req}"
        );
    }
}

#[test]
fn two_udp_sockets_keep_independent_rcvbuf_settings() {
    let _guard = UDP_RCVBUF_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    let sock_a = UdpSocket::new();
    let sock_b = UdpSocket::new();
    assert_eq!(get_rcvbuf(&sock_a), 65536);
    assert_eq!(get_rcvbuf(&sock_b), 65536);

    set_rcvbuf(&sock_a, 8 * 1024);
    set_rcvbuf(&sock_b, 128 * 1024);
    assert_eq!(get_rcvbuf(&sock_a), 16 * 1024);
    assert_eq!(get_rcvbuf(&sock_b), 256 * 1024);

    // Mutate A back and forth; B must stay untouched.
    set_rcvbuf(&sock_a, 16 * 1024);
    assert_eq!(get_rcvbuf(&sock_a), 32 * 1024);
    assert_eq!(get_rcvbuf(&sock_b), 256 * 1024);

    set_rcvbuf(&sock_a, 8 * 1024);
    assert_eq!(get_rcvbuf(&sock_a), 16 * 1024);
    assert_eq!(get_rcvbuf(&sock_b), 256 * 1024);

    // Mutate B back and forth; A must stay untouched.
    set_rcvbuf(&sock_b, 64 * 1024);
    assert_eq!(get_rcvbuf(&sock_b), 128 * 1024);
    assert_eq!(get_rcvbuf(&sock_a), 16 * 1024);

    set_rcvbuf(&sock_b, 128 * 1024);
    assert_eq!(get_rcvbuf(&sock_b), 256 * 1024);
    assert_eq!(get_rcvbuf(&sock_a), 16 * 1024);

    // Zero-regression check: TCP and Raw sockets still keep their legacy option behavior.
    let tcp = TcpSocket::new();
    let req = 8 * 1024usize;
    tcp.set_option(SetSocketOption::ReceiveBuffer(&req))
        .unwrap();
    let mut tcp_rb = 0usize;
    tcp.get_option(GetSocketOption::ReceiveBuffer(&mut tcp_rb))
        .unwrap();
    assert_eq!(tcp_rb, TCP_RX_BUF_LEN);

    let raw = RawSocket::new(RawIpVersion::Ipv4, RawIpProtocol::Icmp);
    raw.set_option(SetSocketOption::ReceiveBuffer(&req))
        .unwrap();
    let mut raw_rb = 0usize;
    raw.get_option(GetSocketOption::ReceiveBuffer(&mut raw_rb))
        .unwrap();
    assert_eq!(raw_rb, RAW_RX_BUF_LEN);

    std::println!(
        "=== V1 ISOLATION === default=65536 req=8192->{} req=131072->{} isolated=ok",
        get_rcvbuf(&sock_a),
        get_rcvbuf(&sock_b)
    );
}

#[test]
fn small_packet_and_zero_byte_flood_bounded_by_overhead() {
    let _guard = UDP_RCVBUF_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    let sock = UdpSocket::new();
    set_rcvbuf(&sock, 8 * 1024); // effective = 16384 B
    let budget = get_rcvbuf(&sock);
    assert_eq!(budget, 16 * 1024);
    bind_udp_for_test(&sock, 41003);

    let mut link = TestLink::new(41103);

    // Zero-byte UDP flood: each packet charges UDP_RX_PACKET_OVERHEAD (512 B).
    let expected_zero_pkts = budget / UDP_RX_PACKET_OVERHEAD;
    assert_eq!(expected_zero_pkts, 32);
    link.send_raw_batch(41003, 100, &[]);
    assert_eq!(rx_used(&sock), expected_zero_pkts * UDP_RX_PACKET_OVERHEAD);
    assert!(rx_used(&sock) <= budget);

    let mut received_zero = 0usize;
    let mut buf = [0u8; 16];
    loop {
        let mut opts = RecvOptions {
            flags: RecvFlags::DONTWAIT,
            ..RecvOptions::default()
        };
        match sock.try_recv(&mut buf[..], &mut opts) {
            Ok(n) => {
                assert_eq!(n, 0);
                received_zero += 1;
            }
            Err(NetError::WouldBlock) => break,
            Err(err) => panic!("unexpected try_recv error: {err:?}"),
        }
    }
    assert_eq!(received_zero, expected_zero_pkts);
    assert_eq!(rx_used(&sock), 0);

    // 128 B small-packet flood: each packet charges 128 + 512 = 640 B.
    let expected_128_pkts = budget / (128 + UDP_RX_PACKET_OVERHEAD);
    assert_eq!(expected_128_pkts, 25);
    link.send_numbered_batch(41003, 0, 200, 128);
    assert_eq!(
        rx_used(&sock),
        expected_128_pkts * (128 + UDP_RX_PACKET_OVERHEAD)
    );
    assert!(rx_used(&sock) <= budget);

    let (pkts, bytes, seqs) = drain_numbered(&sock, 128);
    assert_eq!(pkts, expected_128_pkts);
    assert_eq!(bytes, expected_128_pkts * 128);
    assert_contiguous_seqs(&seqs, 0, expected_128_pkts);
    assert_eq!(rx_used(&sock), 0);
}

#[test]
fn empty_queue_admits_single_max_ipv4_datagram_then_enforces_limit() {
    let _guard = UDP_RCVBUF_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    const MAX_IPV4_UDP_PAYLOAD: usize = 65507;

    for (idx, requested) in [Some(8 * 1024usize), None].into_iter().enumerate() {
        let port = 41004 + idx as u16;
        let sock = UdpSocket::new();
        if let Some(req) = requested {
            set_rcvbuf(&sock, req);
            assert_eq!(get_rcvbuf(&sock), 16 * 1024);
        } else {
            assert_eq!(get_rcvbuf(&sock), 65536);
        }
        bind_udp_for_test(&sock, port);

        let mut link = TestLink::new(41104 + idx as u16);
        let big = make_numbered_payload(42, MAX_IPV4_UDP_PAYLOAD);
        let follow_up = make_numbered_payload(43, 64);

        let handle = link.sender.handle;
        link.send_one_from(handle, port, &big);
        link.step_until_idle();
        // Queue is now over budget; second packet must be dropped immediately.
        link.send_one_from(handle, port, &follow_up);
        link.step_until_idle();
        link.assert_zero_link_drops();

        assert_eq!(
            rx_used(&sock),
            MAX_IPV4_UDP_PAYLOAD + UDP_RX_PACKET_OVERHEAD
        );

        let mut dst = vec![0u8; 65536];
        let mut opts = RecvOptions {
            flags: RecvFlags::DONTWAIT,
            ..RecvOptions::default()
        };
        let n = sock.try_recv(&mut dst[..], &mut opts).unwrap();
        assert_eq!(n, MAX_IPV4_UDP_PAYLOAD);
        assert_eq!(verify_numbered_payload(&dst[..n], MAX_IPV4_UDP_PAYLOAD), 42);
        assert_eq!(rx_used(&sock), 0);

        // Follow-up packet was dropped while over budget.
        let mut opts2 = RecvOptions {
            flags: RecvFlags::DONTWAIT,
            ..RecvOptions::default()
        };
        assert_eq!(
            sock.try_recv(&mut dst[..], &mut opts2),
            Err(NetError::WouldBlock)
        );
    }
}

#[test]
fn udp_recv_flags_and_shutdown_zero_regression() {
    let _guard = UDP_RCVBUF_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    let port = 41006;
    let sock = UdpSocket::new();
    set_rcvbuf(&sock, 32 * 1024);
    assert_eq!(get_rcvbuf(&sock), 64 * 1024);
    sock.set_option(SetSocketOption::RecvTos(&true)).unwrap();
    bind_udp_for_test(&sock, port);

    let mut link = TestLink::new(41106);
    let foreign_handle = link.sender.add_extra_sender(41107);

    // Mark egress IP_TOS on the primary sender flow to verify cmsg metadata survival.
    let remote = IpEndpoint::new(IpAddress::Ipv4(RECEIVER_IP), port);
    let tos_key = EgressIpTosKey::exact(
        IpProtocol::Udp,
        IpEndpoint::new(IpAddress::Ipv4(SENDER_IP), 41106),
        remote,
    )
    .unwrap();
    set_egress_ip_tos(tos_key, 0x2e);

    let pkt0 = make_numbered_payload(0, 64);
    let pkt1 = make_numbered_payload(1, 48);
    let foreign_pkt = make_numbered_payload(99, 32);
    let pkt2 = make_numbered_payload(2, 40);

    let primary_handle = link.sender.handle;
    link.send_one_from(primary_handle, port, &pkt0);
    link.step_until_idle();
    link.send_one_from(primary_handle, port, &pkt1);
    link.step_until_idle();
    link.send_one_from(foreign_handle, port, &foreign_pkt);
    link.step_until_idle();
    link.send_one_from(primary_handle, port, &pkt2);
    link.step_until_idle();
    clear_egress_ip_tos(tos_key);

    assert!(sock.poll().contains(IoEvents::IN));
    let used_before_peek = rx_used(&sock);

    // 1. MSG_PEEK must not consume the packet or alter rx_buffer_used().
    let mut peek_buf = [0u8; 64];
    let mut from = SocketAddrEx::Ip((core::net::Ipv4Addr::UNSPECIFIED, 0).into());
    let mut peek_opts = RecvOptions {
        from: Some(&mut from),
        flags: RecvFlags::PEEK | RecvFlags::DONTWAIT,
        ..RecvOptions::default()
    };
    let n = sock.try_recv(&mut peek_buf[..], &mut peek_opts).unwrap();
    assert_eq!(n, 64);
    assert_eq!(verify_numbered_payload(&peek_buf[..n], 64), 0);
    assert_eq!(rx_used(&sock), used_before_peek);

    // 2. MSG_TRUNC with a smaller buffer must report full datagram len, set truncated,
    //    preserve IP_RECVTOS cmsg, and consume the packet.
    let mut short_buf = [0u8; 16];
    let mut truncated = false;
    let mut cmsg = Vec::new();
    let mut trunc_opts = RecvOptions {
        from: Some(&mut from),
        flags: RecvFlags::TRUNCATE | RecvFlags::DONTWAIT,
        cmsg: Some(&mut cmsg),
        truncated: Some(&mut truncated),
        ..RecvOptions::default()
    };
    let full_len = sock.try_recv(&mut short_buf[..], &mut trunc_opts).unwrap();
    assert_eq!(full_len, 64);
    assert!(truncated);
    assert_eq!(&short_buf[..], &pkt0[..16]);
    assert!(
        cmsg.iter()
            .any(|item| item.clone_box().into_any().downcast_ref::<IpCmsg>()
                == Some(&IpCmsg::Ipv4Tos(0x2e))),
        "expected IP_RECVTOS cmsg to survive recv_with"
    );
    assert_eq!(
        rx_used(&sock),
        used_before_peek - (64 + UDP_RX_PACKET_OVERHEAD)
    );

    // 3. Connected peer filtering: connect to primary sender (port 41106).
    *sock.peer_addr.lock() = Some((
        IpEndpoint::new(IpAddress::Ipv4(SENDER_IP), 41106),
        IpAddress::Ipv4(RECEIVER_IP),
    ));

    // pkt1 from primary sender succeeds.
    let mut buf = [0u8; 64];
    let n = sock
        .try_recv(
            &mut buf[..],
            &mut RecvOptions {
                flags: RecvFlags::DONTWAIT,
                ..RecvOptions::default()
            },
        )
        .unwrap();
    assert_eq!(verify_numbered_payload(&buf[..n], 48), 1);

    // foreign_pkt from port 41107 is filtered out (returns WouldBlock and drops it).
    assert_eq!(
        sock.try_recv(
            &mut buf[..],
            &mut RecvOptions {
                flags: RecvFlags::DONTWAIT,
                ..RecvOptions::default()
            },
        ),
        Err(NetError::WouldBlock)
    );

    // 4. SHUT_RD: already-queued pkt2 must still be read before EOF!
    sock.shutdown(Shutdown::Read).unwrap();
    let mut no_source = true;
    let n = sock
        .try_recv(
            &mut buf[..],
            &mut RecvOptions {
                no_source: Some(&mut no_source),
                ..RecvOptions::default()
            },
        )
        .unwrap();
    assert!(!no_source);
    assert_eq!(verify_numbered_payload(&buf[..n], 40), 2);
    assert_eq!(rx_used(&sock), 0);

    // After draining empty: blocking recv returns EOF (Ok(0), no_source=true),
    // while MSG_DONTWAIT still returns WouldBlock.
    let mut no_source = false;
    assert_eq!(
        sock.try_recv(
            &mut buf[..],
            &mut RecvOptions {
                no_source: Some(&mut no_source),
                ..RecvOptions::default()
            },
        ),
        Ok(0)
    );
    assert!(no_source);
    assert_eq!(
        sock.try_recv(
            &mut buf[..],
            &mut RecvOptions {
                flags: RecvFlags::DONTWAIT,
                ..RecvOptions::default()
            },
        ),
        Err(NetError::WouldBlock)
    );
}

#[test]
fn rcvbuf_batch_capacity_exceeds_64k_on_large_tier() {
    let _guard = UDP_RCVBUF_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    let sock_small = UdpSocket::new();
    let sock_mid = UdpSocket::new();
    let sock_large = UdpSocket::new();

    let default_rb = get_rcvbuf(&sock_small);
    assert_eq!(default_rb, 65536);

    set_rcvbuf(&sock_small, 8 * 1024);
    set_rcvbuf(&sock_mid, 64 * 1024);
    set_rcvbuf(&sock_large, 128 * 1024);

    let small_rb = get_rcvbuf(&sock_small);
    let mid_rb = get_rcvbuf(&sock_mid);
    let large_rb = get_rcvbuf(&sock_large);
    assert_eq!(small_rb, 16 * 1024);
    assert_eq!(mid_rb, 128 * 1024);
    assert_eq!(large_rb, 256 * 1024);

    bind_udp_for_test(&sock_small, 41011);
    bind_udp_for_test(&sock_mid, 41012);
    bind_udp_for_test(&sock_large, 41013);

    let mut link = TestLink::new(41110);

    // Batch 1: 200 x 1024 B (read ONLY after sending finishes).
    link.send_numbered_batch(41011, 0, 200, 1024);
    link.send_numbered_batch(41012, 0, 200, 1024);
    link.send_numbered_batch(41013, 0, 200, 1024);

    let (s_1024_pkts, s_1024_bytes, s_1024_seqs) = drain_numbered(&sock_small, 1024);
    let (m_1024_pkts, m_1024_bytes, m_1024_seqs) = drain_numbered(&sock_mid, 1024);
    let (l_1024_pkts, l_1024_bytes, l_1024_seqs) = drain_numbered(&sock_large, 1024);

    assert_eq!(s_1024_pkts, 10);
    assert_eq!(s_1024_bytes, 10 * 1024);
    assert_contiguous_seqs(&s_1024_seqs, 0, 10);

    assert_eq!(m_1024_pkts, 85);
    assert_eq!(m_1024_bytes, 85 * 1024);
    assert_contiguous_seqs(&m_1024_seqs, 0, 85);

    assert_eq!(l_1024_pkts, 170);
    assert_eq!(l_1024_bytes, 170 * 1024);
    assert!(l_1024_pkts > s_1024_pkts);
    assert!(
        l_1024_bytes > 64 * 1024,
        "128 KiB tier must hold > 64 KiB payload in a single queued batch"
    );
    assert_contiguous_seqs(&l_1024_seqs, 0, 170);
    assert_eq!(rx_used(&sock_small), 0);
    assert_eq!(rx_used(&sock_mid), 0);
    assert_eq!(rx_used(&sock_large), 0);

    // Batch 2: 200 x 128 B
    link.send_numbered_batch(41011, 0, 200, 128);
    link.send_numbered_batch(41013, 0, 200, 128);
    let (s_200x128_pkts, s_200x128_bytes, s_200x128_seqs) = drain_numbered(&sock_small, 128);
    let (l_200x128_pkts, l_200x128_bytes, l_200x128_seqs) = drain_numbered(&sock_large, 128);
    assert_eq!(s_200x128_pkts, 25);
    assert_eq!(s_200x128_bytes, 25 * 128);
    assert_contiguous_seqs(&s_200x128_seqs, 0, 25);
    assert_eq!(l_200x128_pkts, 200);
    assert_eq!(l_200x128_bytes, 200 * 128);
    assert_contiguous_seqs(&l_200x128_seqs, 0, 200);

    // Batch 3: 500 x 128 B (proves removal of the legacy 256-slot PacketMetadata cliff).
    link.send_numbered_batch(41011, 0, 500, 128);
    link.send_numbered_batch(41013, 0, 500, 128);
    let (s_500x128_pkts, s_500x128_bytes, s_500x128_seqs) = drain_numbered(&sock_small, 128);
    let (l_500x128_pkts, l_500x128_bytes, l_500x128_seqs) = drain_numbered(&sock_large, 128);
    assert_eq!(s_500x128_pkts, 25);
    assert_eq!(s_500x128_bytes, 25 * 128);
    assert_contiguous_seqs(&s_500x128_seqs, 0, 25);
    assert_eq!(l_500x128_pkts, 409);
    assert_eq!(l_500x128_bytes, 409 * 128);
    assert!(l_500x128_pkts > 256);
    assert_contiguous_seqs(&l_500x128_seqs, 0, 409);

    std::println!("=== V2 POST-FIX CHENLONGOS BATCH RESULTS ===");
    std::println!("default_readback={default_rb}");
    std::println!("req=8192   readback={small_rb}");
    std::println!("req=65536  readback={mid_rb}");
    std::println!("req=131072 readback={large_rb}");
    std::println!(
        "batch=200x1024B tier=8KiB   pkts={s_1024_pkts} bytes={s_1024_bytes} seq=0..={}",
        s_1024_seqs.last().unwrap()
    );
    std::println!(
        "batch=200x1024B tier=64KiB  pkts={m_1024_pkts} bytes={m_1024_bytes} seq=0..={}",
        m_1024_seqs.last().unwrap()
    );
    std::println!(
        "batch=200x1024B tier=128KiB pkts={l_1024_pkts} bytes={l_1024_bytes} seq=0..={}",
        l_1024_seqs.last().unwrap()
    );
    std::println!("batch=200x128B  tier=8KiB   pkts={s_200x128_pkts} bytes={s_200x128_bytes}");
    std::println!("batch=200x128B  tier=128KiB pkts={l_200x128_pkts} bytes={l_200x128_bytes}");
    std::println!(
        "batch=500x128B  tier=8KiB   pkts={s_500x128_pkts} bytes={s_500x128_bytes} seq=0..={}",
        s_500x128_seqs.last().unwrap()
    );
    std::println!(
        "batch=500x128B  tier=128KiB pkts={l_500x128_pkts} bytes={l_500x128_bytes} seq=0..={}",
        l_500x128_seqs.last().unwrap()
    );
}

#[test]
fn rcvbuf_shrink_preserves_queued_packets_and_enforces_new_limit() {
    let _guard = UDP_RCVBUF_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    // Run both 3A (80 x 1024 B = 80 KiB queued, 0 initial drops) and 3B (200 x 1024 B saturated).
    let scenarios = [
        ("3A", 41021u16, 41121u16, 80u32, 80usize, 1000u32),
        ("3B", 41022u16, 41122u16, 200u32, 170usize, 2000u32),
    ];

    std::println!("=== V3 POST-FIX CHENLONGOS SHRINK RESULTS ===");
    for (label, rx_port, tx_port, batch_count, expected_queued, probe_start) in scenarios {
        let sock = UdpSocket::new();
        set_rcvbuf(&sock, 128 * 1024);
        assert_eq!(get_rcvbuf(&sock), 256 * 1024);
        bind_udp_for_test(&sock, rx_port);

        let mut link = TestLink::new(tx_port);

        // Stage 1: Fill large-tier socket (> 64 KiB queued payload) without reading.
        link.send_numbered_batch(rx_port, 0, batch_count, 1024);
        let used_before_shrink = rx_used(&sock);
        assert_eq!(
            used_before_shrink,
            expected_queued * (1024 + UDP_RX_PACKET_OVERHEAD)
        );
        assert!(expected_queued * 1024 > 64 * 1024);

        // Stage 2: Shrink to 8 KiB BEFORE reading; verify immediate readback and
        // immediate rejection of 10 over-quota probe datagrams.
        set_rcvbuf(&sock, 8 * 1024);
        let after_shrink_rb = get_rcvbuf(&sock);
        assert_eq!(after_shrink_rb, 16 * 1024);
        assert_eq!(rx_used(&sock), used_before_shrink);

        link.send_numbered_batch(rx_port, probe_start, 10, 1024);
        assert_eq!(
            rx_used(&sock),
            used_before_shrink,
            "{label}: over-quota probes must be dropped immediately"
        );

        // Stage 3: Drain all previously queued packets; verify exact original order,
        // intact content, zero probe leakage, and complete accounting release.
        let (drained_pkts, drained_bytes, drained_seqs) = drain_numbered(&sock, 1024);
        assert_eq!(drained_pkts, expected_queued);
        assert_eq!(drained_bytes, expected_queued * 1024);
        assert_contiguous_seqs(&drained_seqs, 0, expected_queued);
        assert_eq!(rx_used(&sock), 0);
        assert!(!sock.poll().contains(IoEvents::IN));

        // Stage 4: Re-send the exact same batch after draining empty; verify the
        // 8 KiB tier capacity now applies.
        link.send_numbered_batch(rx_port, 0, batch_count, 1024);
        let (post_pkts, post_bytes, post_seqs) = drain_numbered(&sock, 1024);
        assert_eq!(post_pkts, 10);
        assert_eq!(post_bytes, 10 * 1024);
        assert_contiguous_seqs(&post_seqs, 0, 10);
        assert_eq!(rx_used(&sock), 0);

        std::println!(
            "shrink_{label} batch={batch_count}x1024B readback_after_shrink={after_shrink_rb} \
             preserved_pkts={drained_pkts} preserved_bytes={drained_bytes} probes_leaked=0 \
             post_drain_pkts={post_pkts} post_drain_bytes={post_bytes}"
        );
    }
}

#[test]
fn rcvbuf_grow_preserves_queued_packets() {
    let _guard = UDP_RCVBUF_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    let sock = UdpSocket::new();
    set_rcvbuf(&sock, 8 * 1024);
    assert_eq!(get_rcvbuf(&sock), 16 * 1024);
    bind_udp_for_test(&sock, 41023);

    let mut link = TestLink::new(41123);

    // Queue 6 x 1024 B while on 8 KiB tier.
    link.send_numbered_batch(41023, 0, 6, 1024);
    assert_eq!(rx_used(&sock), 6 * (1024 + UDP_RX_PACKET_OVERHEAD));

    // Grow to 128 KiB before reading, then send 100 more packets.
    set_rcvbuf(&sock, 128 * 1024);
    assert_eq!(get_rcvbuf(&sock), 256 * 1024);
    link.send_numbered_batch(41023, 6, 100, 1024);

    // All 106 packets (108,544 B > 64 KiB) must be readable in order without loss.
    let (pkts, bytes, seqs) = drain_numbered(&sock, 1024);
    assert_eq!(pkts, 106);
    assert_eq!(bytes, 106 * 1024);
    assert!(bytes > 64 * 1024);
    assert_contiguous_seqs(&seqs, 0, 106);
    assert_eq!(rx_used(&sock), 0);
}
