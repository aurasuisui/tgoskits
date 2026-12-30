//! TCP socket implementation.
//!
//! TCP sockets wrap smoltcp stream sockets with POSIX-like behavior: bind and
//! listen bookkeeping, accept queues, nonblocking readiness, keepalive and
//! TCP_INFO options, orphan cleanup, and route-aware device binding.
//!
//! # smoltcp Boundary
//!
//! The actual TCP state machine, retransmission timers, and stream buffers live
//! in smoltcp. This module owns the public socket state around that core:
//! ephemeral port allocation, wildcard/specific bind registration, listener
//! setup, accepted child socket construction, shutdown semantics, and
//! Linux-compatible error reporting.
//!
//! # Polling Model
//!
//! Socket methods never synchronously drive the full interface poll loop.
//! Instead they mutate the smoltcp socket, call `request_poll()`, register
//! wakers through `PollSet`, and let the unique protocol executor advance
//! timers, handshakes, retransmission, and close states.
//!
//! # Related Side Tables
//!
//! - `TCP_BOUND_PORTS` records public bind ownership.
//! - `LISTEN_TABLE` owns passive-open child sockets and accept wakeups.
//! - `orphan` keeps dropped sockets alive long enough for FIN/TIME-WAIT cleanup.

use alloc::{sync::Arc, vec, vec::Vec};
use core::{
    net::{Ipv4Addr, SocketAddr},
    sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering},
    task::Waker,
};

use ax_io::prelude::*;
use ax_lazyinit::LazyLock;
use ax_sync::RawSpinLock;
use axpoll::{ExclusiveRegistrationSink, IoEvents, Pollable, SharedRegistrationSink};
use axpoll_set::PollSet;
use hashbrown::{HashMap, HashSet};
use smoltcp::{
    iface::SocketHandle,
    socket::tcp as smol,
    time::Duration,
    wire::{IpEndpoint, IpListenEndpoint, IpProtocol},
};

use crate::{
    ConnectStatus, LISTEN_TABLE, NetError, NetResult, ReadinessVersion, RecvFlags, RecvOptions,
    SOCKET_SET, SendOptions, Shutdown, Socket, SocketAddrEx, SocketDeferPollWake, SocketOps,
    addr::{allocate_ephemeral_port, listen_addrs_conflict},
    config::{DeviceBinding, InterfaceId},
    consts::{TCP_RX_BUF_LEN, TCP_TX_BUF_LEN},
    general::GeneralOptions,
    get_control, get_service, interface_by_id,
    ip_tos::{EgressIpTosKey, clear_egress_ip_tos, set_egress_ip_tos},
    options::{
        Configurable, GetSocketOption, SetSocketOption, TcpCongestionControl, TcpInfo,
        TcpInfoOptions, TcpLinger, TcpState,
    },
    receive_starts_next_edge, request_poll,
    state::*,
};

const TCP_KEEPIDLE_DEFAULT_SECS: u32 = 7200;
const TCP_KEEPINTVL_DEFAULT_SECS: u32 = 75;
const TCP_KEEPCNT_DEFAULT: u32 = 9;
const TCP_USER_TIMEOUT_DEFAULT_MS: u32 = 0;
const TCP_KEEPIDLE_MAX_SECS: u32 = 32767;
const TCP_KEEPINTVL_MAX_SECS: u32 = 32767;
const TCP_KEEPCNT_MAX: u32 = 127;
const TCP_INFO_DEFAULT_MSS: u32 = 1460;
const TCP_INFO_DEFAULT_PMTU: u32 = 1500;
const TCP_INFO_INITIAL_RTO_MICROS: u32 = 1_000_000;
const TCP_INFO_DEFAULT_REORDERING: u32 = 3;

/// A TCP socket that provides POSIX-like APIs.
pub struct TcpSocket {
    /// Public high-level socket state gate.
    state: StateLock,
    /// Handle into the global smoltcp socket set.
    handle: SocketHandle,
    /// Bound listen endpoint, or an empty endpoint before bind/connect.
    bound_endpoint: RawSpinLock<IpListenEndpoint>,
    /// Connected peer endpoint once established.
    peer_endpoint: RawSpinLock<Option<IpEndpoint>>,
    /// Currently registered egress IP_TOS policy for this TCP socket.
    tos_key: RawSpinLock<Option<EgressIpTosKey>>,
    /// Whether `bound_endpoint` is registered in `TCP_BOUND_PORTS`.
    bound_registered: AtomicBool,

    /// Shared socket options and blocking helpers.
    general: GeneralOptions,
    linger: RawSpinLock<TcpLinger>,
    // Serialize first observation with the SO_ERROR/read/write consumer under SOCKET_SET.
    reset_seen: AtomicBool,
    write_shutdown: AtomicBool,
    /// Pending Linux errno-style connection error.
    pending_error: AtomicI32,
    /// TCP_KEEPIDLE value in seconds.
    keep_idle_secs: AtomicU32,
    /// TCP_KEEPINTVL value in seconds.
    keep_interval_secs: AtomicU32,
    /// TCP_KEEPCNT value.
    keep_count: AtomicU32,
    /// TCP_USER_TIMEOUT value in milliseconds.
    user_timeout_millis: AtomicU32,
    /// Whether the read half was shut down from the public API.
    rx_closed: AtomicBool,
    /// Shared RX readiness poll set.
    poll_rx: Arc<PollSet>,
    /// Shared TX readiness poll set.
    poll_tx: Arc<PollSet>,
    /// Wakes waiters when the receive side becomes closed.
    poll_rx_closed: PollSet,
    /// Generation published for each socket readiness wake.
    readiness_version: ReadinessVersion,
}

unsafe impl Sync for TcpSocket {}

impl TcpSocket {
    /// Creates a new TCP socket.
    pub fn new() -> Self {
        Self {
            state: StateLock::new(State::Idle),
            handle: SOCKET_SET.add(smol::Socket::new(
                smol::SocketBuffer::new(vec![0; TCP_RX_BUF_LEN]),
                smol::SocketBuffer::new(vec![0; TCP_TX_BUF_LEN]),
            )),
            bound_endpoint: RawSpinLock::new(empty_endpoint()),
            peer_endpoint: RawSpinLock::new(None),
            tos_key: RawSpinLock::new(None),
            bound_registered: AtomicBool::new(false),

            general: GeneralOptions::new(1, 2, 6), // SOCK_STREAM
            linger: RawSpinLock::new(TcpLinger::default()),
            reset_seen: AtomicBool::new(false),
            write_shutdown: AtomicBool::new(false),
            pending_error: AtomicI32::new(0),
            keep_idle_secs: AtomicU32::new(TCP_KEEPIDLE_DEFAULT_SECS),
            keep_interval_secs: AtomicU32::new(TCP_KEEPINTVL_DEFAULT_SECS),
            keep_count: AtomicU32::new(TCP_KEEPCNT_DEFAULT),
            user_timeout_millis: AtomicU32::new(TCP_USER_TIMEOUT_DEFAULT_MS),
            rx_closed: AtomicBool::new(false),
            poll_rx: Arc::new(PollSet::new()),
            poll_tx: Arc::new(PollSet::new()),
            poll_rx_closed: PollSet::new(),
            readiness_version: ReadinessVersion::new(),
        }
    }

    /// Restricts this socket to one interface for route selection.
    pub fn bind_device(&self, interface_id: InterfaceId) -> NetResult {
        if interface_by_id(interface_id).is_none() {
            return Err(NetError::NoSuchDevice);
        }
        self.general.set_device_binding(DeviceBinding {
            bound_if: Some(interface_id),
        });
        Ok(())
    }

    /// Creates a new TCP socket that is already connected.
    fn new_connected(
        handle: SocketHandle,
        local_endpoint: IpEndpoint,
        remote_endpoint: IpEndpoint,
    ) -> Self {
        let result = Self {
            state: StateLock::new(State::Connected),
            handle,
            bound_endpoint: RawSpinLock::new(empty_endpoint()),
            peer_endpoint: RawSpinLock::new(Some(remote_endpoint)),
            tos_key: RawSpinLock::new(None),
            bound_registered: AtomicBool::new(false),

            general: GeneralOptions::new(1, 2, 6), // SOCK_STREAM
            linger: RawSpinLock::new(TcpLinger::default()),
            reset_seen: AtomicBool::new(false),
            write_shutdown: AtomicBool::new(false),
            pending_error: AtomicI32::new(0),
            keep_idle_secs: AtomicU32::new(TCP_KEEPIDLE_DEFAULT_SECS),
            keep_interval_secs: AtomicU32::new(TCP_KEEPINTVL_DEFAULT_SECS),
            keep_count: AtomicU32::new(TCP_KEEPCNT_DEFAULT),
            user_timeout_millis: AtomicU32::new(TCP_USER_TIMEOUT_DEFAULT_MS),
            rx_closed: AtomicBool::new(false),
            poll_rx: Arc::new(PollSet::new()),
            poll_tx: Arc::new(PollSet::new()),
            poll_rx_closed: PollSet::new(),
            readiness_version: ReadinessVersion::new(),
        };
        let endpoint = IpListenEndpoint {
            addr: Some(local_endpoint.addr),
            port: local_endpoint.port,
        };
        *result.bound_endpoint.lock() = endpoint;
        result.general.set_device_binding(
            get_control()
                .local_binding_for(&endpoint)
                .unwrap_or_default(),
        );
        result
    }

    /// Returns the latest readiness wake generation for edge-triggered pollers.
    pub fn readiness_version(&self) -> u64 {
        self.readiness_version.current()
    }
}

impl Default for TcpSocket {
    fn default() -> Self {
        Self::new()
    }
}

/// Private methods
impl TcpSocket {
    fn state(&self) -> State {
        self.state.get()
    }

    #[inline]
    fn is_listening(&self) -> bool {
        self.state() == State::Listening
    }

    fn with_smol_socket<R>(&self, f: impl FnOnce(&mut smol::Socket) -> R) -> R {
        SOCKET_SET.with_socket_mut::<smol::Socket, _, _>(self.handle, f)
    }

    fn egress_ip_tos_key(&self) -> Option<EgressIpTosKey> {
        if self.is_listening() {
            return EgressIpTosKey::listener(IpProtocol::Tcp, *self.bound_endpoint.lock());
        }

        let local = self
            .with_smol_socket(|socket| socket.local_endpoint())
            .or_else(|| {
                let endpoint = *self.bound_endpoint.lock();
                endpoint.addr.map(|addr| IpEndpoint {
                    addr,
                    port: endpoint.port,
                })
            });
        let remote = self
            .with_smol_socket(|socket| socket.remote_endpoint())
            .or_else(|| *self.peer_endpoint.lock());

        EgressIpTosKey::exact(IpProtocol::Tcp, local?, remote?)
    }

    fn sync_egress_ip_tos(&self) {
        let key = self.egress_ip_tos_key();
        let tos = self.general.ip_tos();
        let mut tracked = self.tos_key.lock();
        if *tracked != key {
            if let Some(old) = *tracked {
                clear_egress_ip_tos(old);
            }
            *tracked = key;
        }
        if let Some(key) = key {
            set_egress_ip_tos(key, tos);
        }
    }

    fn clear_tracked_egress_ip_tos(&self) {
        if let Some(key) = self.tos_key.lock().take() {
            clear_egress_ip_tos(key);
        }
    }

    fn tcp_info_snapshot(&self) -> TcpInfo {
        self.with_smol_socket(|socket| {
            let send_queue = socket.send_queue().min(u32::MAX as usize) as u32;
            let snd_mss = TCP_INFO_DEFAULT_MSS;

            let mut options = TcpInfoOptions::empty();
            if socket.timestamp_enabled() {
                options |= TcpInfoOptions::TIMESTAMPS;
            }

            TcpInfo {
                state: tcp_state_info(socket.state()),
                options,
                rto_micros: socket
                    .timeout()
                    .map(duration_micros_u32)
                    .unwrap_or(TCP_INFO_INITIAL_RTO_MICROS),
                ato_micros: socket.ack_delay().map(duration_micros_u32).unwrap_or(0),
                snd_mss,
                rcv_mss: snd_mss,
                notsent_bytes: send_queue,
                pmtu: TCP_INFO_DEFAULT_PMTU,
                advmss: snd_mss,
                reordering: TCP_INFO_DEFAULT_REORDERING,
                snd_wnd: 0,
                ..Default::default()
            }
        })
    }

    fn bound_endpoint(&self) -> NetResult<IpListenEndpoint> {
        let endpoint = *self.bound_endpoint.lock();
        if endpoint.port == 0 {
            return Err(NetError::InvalidInput);
        }
        Ok(endpoint)
    }

    fn poll_connect(&self) -> IoEvents {
        let mut events = IoEvents::empty();
        self.with_smol_socket(|socket| match socket.state() {
            smol::State::SynSent | smol::State::SynReceived => {
                // wait for connection
            }
            smol::State::Established => {
                self.pending_error.store(0, Ordering::Release);
                self.state.set(State::Connected); // connected
                *self.peer_endpoint.lock() = socket.remote_endpoint();
                debug!(
                    "TCP socket {}: connected to {}",
                    self.handle,
                    socket.remote_endpoint().unwrap(),
                );
                events.set(IoEvents::OUT, true);
            }
            state => {
                *self.peer_endpoint.lock() = None;
                self.pending_error
                    .store(syscalls::Errno::ECONNREFUSED.into_raw(), Ordering::Release);
                self.state.set(State::Closed); // connection failed
                debug!(
                    "TCP socket {}: connect failed in state {:?}",
                    self.handle, state
                );
                events.set(IoEvents::OUT, true);
                events.set(IoEvents::ERR, true);
                events.set(IoEvents::HUP, true);
            }
        });
        events
    }

    // A received RST clears the tuple. Track peer-FIN entry under SOCKET_SET
    // so CloseWait -> RST latches EPIPE (preserving EOF on recv) while abrupt
    // resets without a peer FIN latch ECONNRESET. Leave queued data readable
    // before reporting ECONNRESET to recv.
    fn observe_reset(&self, socket: &mut smol::Socket) {
        if peer_fin_state(socket.state()) {
            PEER_FIN_HANDLES.lock().insert(self.handle);
            return;
        }
        if socket.state() == smol::State::Closed
            && self.state.get() == State::Connected
            && socket.remote_endpoint().is_none()
            && !self.reset_seen.load(Ordering::Relaxed)
        {
            let peer_fin = PEER_FIN_HANDLES.lock().contains(&self.handle)
                || matches!(socket.peek(0), Err(smol::RecvError::Finished));
            if self.write_shutdown.load(Ordering::Relaxed) && peer_fin {
                return;
            }
            let err = if peer_fin {
                syscalls::Errno::EPIPE.into_raw()
            } else {
                syscalls::Errno::ECONNRESET.into_raw()
            };
            self.reset_seen.store(true, Ordering::Relaxed);
            self.pending_error.store(err, Ordering::Release);
        }
    }

    fn take_recv_reset(&self, socket: &mut smol::Socket) -> NetResult {
        self.observe_reset(socket);
        if self.reset_seen.load(Ordering::Relaxed)
            && self
                .pending_error
                .compare_exchange(
                    syscalls::Errno::ECONNRESET.into_raw(),
                    0,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                )
                .is_ok()
        {
            return Err(NetError::ConnectionReset);
        }
        Ok(())
    }

    fn take_send_reset(&self, socket: &mut smol::Socket) -> NetResult {
        self.observe_reset(socket);
        if self.reset_seen.load(Ordering::Relaxed) {
            let err = self.pending_error.swap(0, Ordering::AcqRel);
            if err == syscalls::Errno::ECONNRESET.into_raw() {
                return Err(NetError::ConnectionReset);
            }
            return Err(NetError::BrokenPipe);
        }
        Ok(())
    }

    fn poll_stream(&self) -> IoEvents {
        let mut events = IoEvents::empty();
        self.with_smol_socket(|socket| {
            self.observe_reset(socket);
            events.set(
                IoEvents::ERR,
                self.pending_error.load(Ordering::Acquire) != 0,
            );
            events.set(IoEvents::HUP, self.reset_seen.load(Ordering::Relaxed));
            events.set(
                IoEvents::IN,
                !self.rx_closed.load(Ordering::Acquire)
                    && (!socket.may_recv() || socket.can_recv()),
            );
            events.set(IoEvents::OUT, !socket.may_send() || socket.can_send());
        });
        events
    }

    fn poll_listener(&self) -> IoEvents {
        let mut events = IoEvents::empty();
        let endpoint = self.bound_endpoint().unwrap();
        let sockets = SOCKET_SET.inner.lock();
        events.set(
            IoEvents::IN,
            LISTEN_TABLE.can_accept(endpoint, &sockets).unwrap(),
        );
        events
    }
}

impl Configurable for TcpSocket {
    fn get_option_inner(&self, option: &mut GetSocketOption) -> NetResult<bool> {
        use GetSocketOption as O;

        if let O::Error(error) = option {
            **error = self.with_smol_socket(|socket| {
                self.observe_reset(socket);
                self.pending_error.swap(0, Ordering::AcqRel)
            });
            return Ok(true);
        }

        if self.general.get_option_inner(option)? {
            return Ok(true);
        }

        match option {
            O::Linger(linger) => **linger = *self.linger.lock(),
            O::NoDelay(no_delay) => {
                **no_delay = self.with_smol_socket(|socket| !socket.nagle_enabled());
            }
            O::KeepAlive(keep_alive) => {
                **keep_alive = self.with_smol_socket(|socket| socket.keep_alive().is_some());
            }
            O::MaxSegment(max_segment) => {
                // TODO(mivik): get actual MSS
                **max_segment = 1460;
            }
            O::TcpKeepIdle(keep_idle) => {
                **keep_idle = self.keep_idle_secs.load(Ordering::Relaxed);
            }
            O::TcpKeepInterval(keep_interval) => {
                **keep_interval = self.keep_interval_secs.load(Ordering::Relaxed);
            }
            O::TcpKeepCount(keep_count) => {
                **keep_count = self.keep_count.load(Ordering::Relaxed);
            }
            O::TcpUserTimeout(user_timeout) => {
                **user_timeout = self.user_timeout_millis.load(Ordering::Relaxed);
            }
            O::SendBuffer(size) => {
                **size = TCP_TX_BUF_LEN;
            }
            O::ReceiveBuffer(size) => {
                **size = TCP_RX_BUF_LEN;
            }
            O::TcpInfo(info) => {
                **info = self.tcp_info_snapshot();
            }
            O::TcpCongestionControl(congestion_control) => {
                **congestion_control =
                    self.with_smol_socket(|socket| match socket.congestion_control() {
                        smol::CongestionControl::None => TcpCongestionControl::None,
                    });
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn set_option_inner(&self, option: SetSocketOption) -> NetResult<bool> {
        use SetSocketOption as O;

        if let O::IpTos(tos) = option {
            self.general.set_ip_tos(*tos);
            self.sync_egress_ip_tos();
            return Ok(true);
        }

        if self.general.set_option_inner(option)? {
            return Ok(true);
        }

        match option {
            O::Linger(value) => {
                let mut linger = self.linger.lock();
                linger.enabled = value.enabled;
                if value.enabled {
                    linger.seconds = value.seconds;
                }
            }
            O::NoDelay(no_delay) => {
                self.with_smol_socket(|socket| {
                    socket.set_nagle_enabled(!no_delay);
                });
            }
            O::KeepAlive(keep_alive) => {
                let interval =
                    Duration::from_secs(self.keep_idle_secs.load(Ordering::Relaxed) as u64);
                self.with_smol_socket(|socket| {
                    socket.set_keep_alive(keep_alive.then_some(interval));
                });
            }
            O::TcpKeepIdle(keep_idle) => {
                if *keep_idle == 0 || *keep_idle > TCP_KEEPIDLE_MAX_SECS {
                    return Err(NetError::InvalidInput);
                }
                self.keep_idle_secs.store(*keep_idle, Ordering::Relaxed);
                let interval = Duration::from_secs(*keep_idle as u64);
                self.with_smol_socket(|socket| {
                    if socket.keep_alive().is_some() {
                        socket.set_keep_alive(Some(interval));
                    }
                });
            }
            O::TcpKeepInterval(keep_interval) => {
                if *keep_interval == 0 || *keep_interval > TCP_KEEPINTVL_MAX_SECS {
                    return Err(NetError::InvalidInput);
                }
                self.keep_interval_secs
                    .store(*keep_interval, Ordering::Relaxed);
            }
            O::TcpKeepCount(keep_count) => {
                if *keep_count == 0 || *keep_count > TCP_KEEPCNT_MAX {
                    return Err(NetError::InvalidInput);
                }
                self.keep_count.store(*keep_count, Ordering::Relaxed);
            }
            O::TcpUserTimeout(user_timeout) => {
                self.user_timeout_millis
                    .store(*user_timeout, Ordering::Relaxed);
            }
            O::TcpCongestionControl(congestion_control) => {
                self.with_smol_socket(|socket| match congestion_control {
                    TcpCongestionControl::None => {
                        socket.set_congestion_control(smol::CongestionControl::None);
                    }
                });
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
}
impl SocketOps for TcpSocket {
    fn bind(&self, local_addr: SocketAddrEx) -> NetResult {
        let mut local_addr = local_addr.into_ip()?;
        self.state
            .lock(State::Idle)
            .map_err(|_| NetError::InvalidInput)?
            .transit(State::Idle, || {
                // TODO: check addr is available
                if local_addr.port() == 0 {
                    local_addr.set_port(get_ephemeral_port()?);
                }
                if self.bound_endpoint.lock().port != 0 {
                    return Err(NetError::InvalidInput);
                }
                let endpoint = IpListenEndpoint {
                    addr: if local_addr.ip().is_unspecified() {
                        None
                    } else {
                        Some(local_addr.ip().into())
                    },
                    port: local_addr.port(),
                };
                if !self.general.reuse_address()
                    && !self.general.reuse_port()
                    && !LISTEN_TABLE.can_listen(endpoint)
                {
                    return Err(NetError::AddrInUse);
                }
                let binding = get_control().local_binding_for(&endpoint)?;
                self.register_bound_endpoint(endpoint)?;
                *self.bound_endpoint.lock() = endpoint;
                if binding.bound_if.is_some() {
                    self.general.set_device_binding(binding);
                }
                debug!("TCP socket {}: binding to {}", self.handle, local_addr);
                Ok(())
            })
    }

    fn start_connect(&self, remote_addr: SocketAddrEx) -> NetResult<ConnectStatus> {
        let remote_addr = remote_addr.into_ip()?;
        self.begin_connect(remote_addr)?;
        request_poll();
        Ok(ConnectStatus::InProgress)
    }

    fn connect_status(&self) -> NetResult<ConnectStatus> {
        match self.state.get() {
            State::Connected => return Ok(ConnectStatus::Connected),
            State::Connecting => {}
            State::Closed => return Err(NetError::ConnectionRefused),
            _ => return Err(NetError::InvalidInput),
        }
        request_poll();
        let events = self.poll_connect();
        if !events.contains(IoEvents::OUT) {
            Ok(ConnectStatus::InProgress)
        } else if self.state.get() == State::Connected {
            Ok(ConnectStatus::Connected)
        } else {
            Err(NetError::ConnectionRefused)
        }
    }

    fn listen(&self, backlog: usize) -> NetResult {
        if let Ok(guard) = self.state.lock(State::Idle) {
            guard.transit(State::Listening, || {
                let mut bound_endpoint = *self.bound_endpoint.lock();
                if bound_endpoint.port == 0 {
                    bound_endpoint.port = get_ephemeral_port()?;
                }
                let binding = get_control().local_binding_for(&bound_endpoint)?;
                self.with_bound_endpoint_registered(bound_endpoint, || {
                    LISTEN_TABLE.listen(bound_endpoint, backlog, self.general.reuse_port())
                })?;
                *self.bound_endpoint.lock() = bound_endpoint;
                self.sync_egress_ip_tos();
                if binding.bound_if.is_some() {
                    self.general.set_device_binding(binding);
                }
                debug!("listening on {}", bound_endpoint);
                Ok(())
            })?;
        } else {
            // ignore simultaneous `listen`s.
        }
        Ok(())
    }

    fn is_listening(&self) -> bool {
        self.state.get() == State::Listening
    }

    fn try_accept(&self) -> NetResult<Socket> {
        if self.state.get() != State::Listening {
            return Err(NetError::InvalidInput);
        }

        let bound_endpoint = self.bound_endpoint()?;
        request_poll();
        let accepted = {
            let mut sockets = SOCKET_SET.inner.lock();
            let accepted = LISTEN_TABLE.accept(bound_endpoint, &mut sockets)?;
            if matches!(LISTEN_TABLE.can_accept(bound_endpoint, &sockets), Ok(false)) {
                // Preserve the empty interval for EPOLLET even when another
                // connection arrives before the next poll. Holding SOCKET_SET
                // prevents protocol progress between draining and publication.
                // A concurrent unlisten must not turn an already accepted
                // child's ownership into an error after it left the queue.
                self.readiness_version.publish();
            }
            accepted
        };
        Ok({
            let socket = TcpSocket::new_connected(
                accepted.handle,
                accepted.local_endpoint,
                accepted.remote_endpoint,
            );
            *socket.linger.lock() = *self.linger.lock();
            socket.general.set_ip_tos(self.general.ip_tos());
            socket.sync_egress_ip_tos();
            debug!(
                "accepted connection from {}, {}",
                accepted.handle, accepted.remote_endpoint
            );
            socket.into()
        })
    }

    fn try_send(&self, mut src: impl Read + IoBuf, _options: &mut SendOptions) -> NetResult<usize> {
        if src.remaining() == 0 {
            return Ok(0);
        }
        request_poll();
        let result = self.with_smol_socket(|socket| {
            self.take_send_reset(socket)?;
            if !socket.is_active() {
                Err(NetError::NotConnected)
            } else if !socket.can_send() {
                Err(NetError::WouldBlock)
            } else {
                let len = socket
                    .send(|buffer| {
                        let result = src.read(buffer);
                        let len = result.unwrap_or(0);
                        (len, result)
                    })
                    .map_err(|_| NetError::NotConnected)??;
                Ok(len)
            }
        });
        if result.as_ref().is_ok_and(|sent| *sent > 0) {
            request_poll();
        }
        result
    }

    fn try_recv(
        &self,
        mut dst: impl Write + IoBufMut,
        options: &mut RecvOptions<'_>,
    ) -> NetResult<usize> {
        if self.rx_closed.load(Ordering::Acquire) {
            return Err(NetError::NotConnected);
        }
        if self.state.get() == State::Closed {
            return Err(NetError::NotConnected);
        }
        request_poll();
        let mut total = 0;
        let result = self.with_smol_socket(|socket| {
            if socket.recv_queue() > 0 {
                if options.flags.contains(RecvFlags::PEEK) {
                    dst.write(
                        socket
                            .peek(dst.remaining_mut())
                            .map_err(|_| NetError::NotConnected)?,
                    )
                    .map_err(NetError::from)
                } else {
                    // Drain currently available bytes from RX queue without waiting.
                    // This loop copies across smoltcp's internal buffer segments to fill
                    // the user buffer with as many bytes as are ready, but does not block
                    // waiting for more data to arrive.
                    while socket.recv_queue() > 0 && dst.remaining_mut() > 0 {
                        let len = socket
                            .recv(|buf| {
                                let result = dst.write(buf).map_err(NetError::from);
                                let len = result.unwrap_or(0);
                                (len, result)
                            })
                            .map_err(|_| NetError::NotConnected)??;
                        if len == 0 {
                            break;
                        }
                        total += len;
                    }
                    if receive_starts_next_edge(total, socket.recv_queue()) {
                        // Linux EPOLLET treats data arriving after the receive
                        // queue was drained as a new edge even if epoll did not
                        // sample the empty interval. Preserve that epoch for
                        // the polling POSIX epoll adapter.
                        self.readiness_version.publish();
                    }
                    Ok(total)
                }
            } else if !socket.may_recv() {
                self.take_recv_reset(socket)?;
                Ok(0)
            } else {
                Err(NetError::WouldBlock)
            }
        });
        if total > 0 {
            // Consuming RX space can reopen the advertised TCP window. The
            // entry request may already have completed on the protocol CPU,
            // so publish this mutation after releasing the socket-set lock.
            // Keep this notification even if a later buffer write failed.
            request_poll();
        }
        result
    }

    fn recv_available(&self) -> NetResult<usize> {
        if self.state.get() == State::Listening {
            return Err(NetError::InvalidInput);
        }
        let available = self.with_smol_socket(|socket| socket.recv_queue());
        if available > 0 {
            return Ok(available);
        }
        request_poll();
        Ok(self.with_smol_socket(|socket| socket.recv_queue()))
    }

    fn local_addr(&self) -> NetResult<SocketAddrEx> {
        let endpoint = self.with_smol_socket(|socket| {
            socket
                .local_endpoint()
                .map(|endpoint| IpListenEndpoint {
                    addr: Some(endpoint.addr),
                    port: endpoint.port,
                })
                .unwrap_or_else(|| *self.bound_endpoint.lock())
        });
        Ok(SocketAddrEx::Ip(SocketAddr::new(
            endpoint
                .addr
                .map_or_else(|| Ipv4Addr::UNSPECIFIED.into(), Into::into),
            endpoint.port,
        )))
    }

    fn peer_addr(&self) -> NetResult<SocketAddrEx> {
        self.with_smol_socket(|socket| {
            Ok(SocketAddrEx::Ip(
                socket
                    .remote_endpoint()
                    .or_else(|| *self.peer_endpoint.lock())
                    .ok_or(NetError::NotConnected)?
                    .into(),
            ))
        })
    }

    fn shutdown(&self, how: Shutdown) -> NetResult {
        // TODO(mivik): shutdown
        if how.has_read() {
            self.rx_closed.store(true, Ordering::Release);
            // rx_closed is visible before waking RDHUP/EOF waiters.
            self.readiness_version.publish();
            unsafe { self.poll_rx_closed.wake(IoEvents::RDHUP | IoEvents::IN) };
        }

        // A half-shutdown keeps the public socket connected. smoltcp's
        // `close` drives the write side through FIN without changing the
        // public state, so only a full shutdown may transition the public
        // state and release the socket's binding. Keep the state guard for
        // half-shutdowns as well so shutdown remains serialized with other
        // connected-socket operations.
        if let Ok(guard) = self.state.lock(State::Connected) {
            if how.has_read() && how.has_write() {
                guard.transit(State::Closed, || {
                    self.with_smol_socket(|socket| {
                        debug!("TCP socket {}: shutting down", self.handle);
                        socket.close();
                    });
                    self.clear_tracked_egress_ip_tos();
                    self.unregister_bound_endpoint();
                    *self.bound_endpoint.lock() = empty_endpoint();
                    request_poll();
                    Ok(())
                })?;
            } else {
                guard.transit(State::Connected, || {
                    if how.has_write() {
                        self.with_smol_socket(|socket| {
                            debug!("TCP socket {}: shutting down write side", self.handle);
                            let state = socket.state();
                            if peer_fin_state(state) {
                                PEER_FIN_HANDLES.lock().insert(self.handle);
                            }
                            if matches!(
                                state,
                                smol::State::SynReceived
                                    | smol::State::Established
                                    | smol::State::CloseWait
                            ) {
                                self.write_shutdown.store(true, Ordering::Relaxed);
                            }
                            socket.close();
                        });
                        request_poll();
                    }
                    Ok(())
                })?;
            }
        }

        // listener
        if let Ok(guard) = self.state.lock(State::Listening) {
            guard.transit(State::Closed, || {
                LISTEN_TABLE.unlisten(self.bound_endpoint()?);
                self.clear_tracked_egress_ip_tos();
                self.unregister_bound_endpoint();
                *self.bound_endpoint.lock() = empty_endpoint();
                request_poll();
                Ok(())
            })?;
        }

        // ignore for other states
        Ok(())
    }
}

impl Pollable for TcpSocket {
    fn poll(&self) -> IoEvents {
        request_poll();
        let mut events = match self.state.get() {
            State::Connecting => self.poll_connect(),
            State::Connected | State::Idle | State::Closed => self.poll_stream(),
            State::Listening => self.poll_listener(),
            State::Busy => IoEvents::empty(),
        };
        events.set(IoEvents::RDHUP, self.rx_closed.load(Ordering::Acquire));
        events
    }

    unsafe fn register_shared(&self, sink: &mut dyn SharedRegistrationSink, events: IoEvents) {
        self.register_poll_sources(events, |poll, interests| unsafe {
            sink.register_shared(poll, interests)
        });
    }

    unsafe fn register_exclusive(
        &self,
        sink: &mut dyn ExclusiveRegistrationSink,
        events: IoEvents,
    ) {
        self.register_poll_sources(events, |poll, interests| unsafe {
            sink.register_exclusive(poll, interests)
        });
    }
}

impl TcpSocket {
    fn register_poll_sources(
        &self,
        events: IoEvents,
        mut register: impl FnMut(&PollSet, IoEvents),
    ) {
        let mut accept_registration = None;
        if self.state.get() == State::Listening && events.intersects(IoEvents::IN | IoEvents::RDHUP)
        {
            let port = self.bound_endpoint.lock().port;
            if port != 0 {
                let endpoint = *self.bound_endpoint.lock();
                if let Some(accept_poll) = LISTEN_TABLE.accept_poll(endpoint) {
                    // accept registration runs from task poll context after
                    // releasing the listen-table lock.
                    register(&accept_poll, IoEvents::IN);
                    let accept_waker = LISTEN_TABLE.accept_waker(accept_poll.clone());
                    accept_registration = Some((endpoint, accept_poll, accept_waker));
                }
            }
        }
        let recv_waker = if events.intersects(IoEvents::IN | IoEvents::RDHUP) {
            // Socket registration runs from task poll context before taking the
            // socket-set lock.
            register(&self.poll_rx, IoEvents::IN | IoEvents::RDHUP);
            Some(Waker::from(Arc::new(SocketDeferPollWake::new(
                self.poll_rx.clone(),
                IoEvents::IN | IoEvents::RDHUP,
                self.readiness_version.clone(),
            ))))
        } else {
            None
        };
        let send_waker = if events.contains(IoEvents::OUT) {
            // Socket registration runs from task poll context before taking the
            // socket-set lock.
            register(&self.poll_tx, IoEvents::OUT);
            Some(Waker::from(Arc::new(SocketDeferPollWake::new(
                self.poll_tx.clone(),
                IoEvents::OUT,
                self.readiness_version.clone(),
            ))))
        } else {
            None
        };
        if let Some((endpoint, accept_poll, accept_waker)) = accept_registration.as_ref() {
            let mut sockets = SOCKET_SET.inner.lock();
            LISTEN_TABLE.register_pending_accept_wakers(
                *endpoint,
                &mut sockets,
                accept_poll,
                accept_waker,
            );
        }
        self.with_smol_socket(|socket| {
            if let Some(waker) = recv_waker.as_ref() {
                socket.register_recv_waker(waker);
            }
            if let Some(waker) = send_waker.as_ref() {
                socket.register_send_waker(waker);
            }
        });
        if events.intersects(IoEvents::IN | IoEvents::OUT | IoEvents::RDHUP) {
            register(&self.poll_rx, events);
            self.general
                .register_waker(&Waker::from(Arc::new(SocketDeferPollWake::new(
                    self.poll_rx.clone(),
                    events,
                    self.readiness_version.clone(),
                ))));
        }
        if events.contains(IoEvents::RDHUP) {
            // Registration happens from the OS-owned socket wait context.
            register(&self.poll_rx_closed, IoEvents::RDHUP | IoEvents::IN);
        }
    }
}

impl TcpSocket {
    fn linger_seconds(&self) -> Option<u32> {
        let linger = *self.linger.lock();
        linger.enabled.then_some(linger.seconds)
    }

    /// Start final close after detaching the last file reference.
    ///
    /// Only a blocking socket with a positive timeout needs an OS wait.
    /// The future owns the socket until the FIN is acknowledged. Dropping it
    /// on timeout or interruption hands teardown to the normal orphan path.
    pub fn into_linger(self) -> Option<(core::time::Duration, impl Future<Output = NetResult>)> {
        let seconds = self.linger_seconds()?;
        if seconds == 0 || self.general.nonblocking() {
            return None;
        }
        let pending = self.with_smol_socket(|socket| {
            if matches!(
                socket.state(),
                smol::State::Established | smol::State::SynReceived | smol::State::CloseWait
            ) {
                socket.close();
            }
            fin_pending(socket.state())
        });
        if !pending {
            return None;
        }
        request_poll();
        let wait = async move {
            // A send queue of zero does not cover FIN. Register for TX state
            // transitions and recheck under SOCKET_SET before parking.
            crate::poll_socket_io(&self, IoEvents::OUT, false, || {
                if self.with_smol_socket(|s| fin_pending(s.state())) {
                    Err(NetError::WouldBlock)
                } else {
                    Ok(())
                }
            })
            .await
        };
        Some((core::time::Duration::from_secs(seconds.into()), wait))
    }
}

// Track TCP handles that have entered a peer-FIN state under SOCKET_SET so
// later CloseWait -> RST (EPIPE + EOF) and TIME-WAIT / LAST-ACK expiry
// (graceful EOF) remain distinguishable from abrupt resets (ECONNRESET) even
// while unread bytes remain in rx_buffer or after smoltcp's reset() clears
// rx_fin_received. Every SocketSet removal clears the handle before reuse.
static PEER_FIN_HANDLES: LazyLock<ax_sync::Mutex<HashSet<SocketHandle>>> =
    LazyLock::new(|| ax_sync::Mutex::new(HashSet::new()));

fn peer_fin_state(state: smol::State) -> bool {
    matches!(
        state,
        smol::State::CloseWait
            | smol::State::Closing
            | smol::State::LastAck
            | smol::State::TimeWait
    )
}

pub(crate) fn forget_peer_fin(handle: SocketHandle) {
    PEER_FIN_HANDLES.lock().remove(&handle);
}

pub(crate) fn observe_peer_fins(sockets: &smoltcp::iface::SocketSet<'_>) {
    let mut peer_fins = PEER_FIN_HANDLES.lock();
    for (handle, socket) in sockets.iter() {
        if let smoltcp::socket::Socket::Tcp(tcp) = socket
            && peer_fin_state(tcp.state())
        {
            peer_fins.insert(handle);
        }
    }
}

fn fin_pending(state: smol::State) -> bool {
    matches!(
        state,
        smol::State::FinWait1 | smol::State::Closing | smol::State::LastAck
    )
}

impl Drop for TcpSocket {
    fn drop(&mut self) {
        let endpoint = *self.bound_endpoint.lock();
        if self.state.get() == State::Listening && endpoint.port != 0 {
            LISTEN_TABLE.unlisten(endpoint);
        }

        let abort = self.linger_seconds() == Some(0);
        let should_orphan = self.with_smol_socket(|socket| {
            use smol::State::*;
            forget_peer_fin(self.handle);
            match socket.state() {
                Closed | Listen | SynSent => false,
                TimeWait => true,
                SynReceived | Established | CloseWait | FinWait1 | FinWait2 | Closing | LastAck => {
                    if abort {
                        socket.abort();
                    } else {
                        socket.close();
                    }
                    true
                }
            }
        });

        // Unbind from API layer (port registry, etc.)
        self.clear_tracked_egress_ip_tos();
        self.unregister_bound_endpoint();

        if should_orphan {
            // Keep the smoltcp socket alive after the user-facing handle is gone.
            let timestamp = smoltcp::time::Instant::from_micros_const(
                (ax_hal::time::monotonic_time_nanos() / 1_000) as i64,
            );
            crate::orphan::add_orphan(self.handle, timestamp);
        } else {
            SOCKET_SET.remove(self.handle);
        }

        // Ask the unique protocol executor to process teardown.
        crate::request_poll();
    }
}

fn duration_micros_u32(value: Duration) -> u32 {
    value.total_micros().min(u32::MAX as u64) as u32
}

fn tcp_state_info(state: smol::State) -> TcpState {
    match state {
        smol::State::Closed => TcpState::Closed,
        smol::State::Listen => TcpState::Listen,
        smol::State::SynSent => TcpState::SynSent,
        smol::State::SynReceived => TcpState::SynReceived,
        smol::State::Established => TcpState::Established,
        smol::State::FinWait1 => TcpState::FinWait1,
        smol::State::FinWait2 => TcpState::FinWait2,
        smol::State::CloseWait => TcpState::CloseWait,
        smol::State::Closing => TcpState::Closing,
        smol::State::LastAck => TcpState::LastAck,
        smol::State::TimeWait => TcpState::TimeWait,
    }
}

const fn empty_endpoint() -> IpListenEndpoint {
    IpListenEndpoint {
        addr: None,
        port: 0,
    }
}

impl TcpSocket {
    /// Starts an active open and leaves completion to the protocol executor.
    fn begin_connect(&self, remote_addr: SocketAddr) -> NetResult {
        self.state
            .lock(State::Idle)
            .map_err(|state| {
                if state == State::Connecting {
                    NetError::InProgress
                } else {
                    // TODO(mivik): error code
                    NetError::AlreadyConnected
                }
            })?
            .transit(State::Connecting, || {
                self.pending_error.store(0, Ordering::Release);
                // TODO: check remote addr unreachable
                // let (bound_endpoint, remote_endpoint) = self.get_endpoint_pair(remote_addr)?;
                let remote_endpoint = IpEndpoint::from(remote_addr);
                let mut bound_endpoint = *self.bound_endpoint.lock();

                // Record original bind state before modifying
                let was_unbound_or_unspecified =
                    bound_endpoint.addr.is_none_or(|addr| addr.is_unspecified());
                let had_explicit_device_binding = self.general.device_binding().bound_if.is_some();

                // Fill source address if unbound or bound to 0.0.0.0
                if bound_endpoint.addr.is_none_or(|addr| addr.is_unspecified()) {
                    bound_endpoint.addr = Some(
                        get_control()
                            .select_route_with_binding(
                                &remote_endpoint.addr,
                                self.general.device_binding(),
                            )?
                            .source,
                    );
                }
                if bound_endpoint.port == 0 {
                    bound_endpoint.port = get_ephemeral_port()?;
                }
                info!(
                    "TCP connection from {} to {}",
                    bound_endpoint, remote_endpoint
                );
                self.with_bound_endpoint_registered(bound_endpoint, || {
                    let mut service = get_service();
                    let context = service.iface.context();
                    self.with_smol_socket(|socket| {
                        socket
                            .connect(context, remote_endpoint, bound_endpoint)
                            .map_err(|e| match e {
                                smol::ConnectError::InvalidState => NetError::AlreadyConnected,
                                smol::ConnectError::Unaddressable => NetError::ConnectionRefused,
                            })?;
                        Ok::<(), NetError>(())
                    })
                })?;
                *self.bound_endpoint.lock() = bound_endpoint;

                // Only set device binding if was originally unbound or bound to 0.0.0.0
                // Binding to a specific IP should lock the interface
                if !had_explicit_device_binding && was_unbound_or_unspecified {
                    self.general
                        .set_device_binding(get_control().local_binding_for(&bound_endpoint)?);
                }
                // else: bound to specific IP, keep existing interface binding
                self.sync_egress_ip_tos();

                Ok(())
            })
    }

    /// Registers the public TCP bind side table if not already registered.
    fn register_bound_endpoint(&self, endpoint: IpListenEndpoint) -> NetResult {
        if !self.bound_registered.load(Ordering::Acquire) {
            register_tcp_bound(endpoint, self.general.reuse_port())?;
            self.bound_registered.store(true, Ordering::Release);
        }
        Ok(())
    }

    fn with_bound_endpoint_registered<R>(
        &self,
        endpoint: IpListenEndpoint,
        f: impl FnOnce() -> NetResult<R>,
    ) -> NetResult<R> {
        let register_bound = !self.bound_registered.load(Ordering::Acquire);
        if register_bound {
            register_tcp_bound(endpoint, self.general.reuse_port())?;
        }
        match f() {
            Ok(value) => {
                if register_bound {
                    self.bound_registered.store(true, Ordering::Release);
                }
                Ok(value)
            }
            Err(err) => {
                if register_bound {
                    unregister_tcp_bound(endpoint);
                }
                Err(err)
            }
        }
    }

    /// Removes the public TCP bind side-table entry, if present.
    fn unregister_bound_endpoint(&self) {
        if self.bound_registered.swap(false, Ordering::AcqRel) {
            unregister_tcp_bound(*self.bound_endpoint.lock());
        }
    }
}

/// One TCP bind ownership record. Several records may share a port only when
/// every binder requested SO_REUSEPORT on the identical local address, mirroring
/// Linux's reuseport group semantics.
struct TcpBoundEntry {
    addr: Option<smoltcp::wire::IpAddress>,
    reuse_port: bool,
}

static TCP_BOUND_PORTS: LazyLock<RawSpinLock<HashMap<u16, Vec<TcpBoundEntry>>>> =
    LazyLock::new(|| RawSpinLock::new(HashMap::new()));

/// Registers TCP bind ownership with wildcard/specific address conflicts.
///
/// A binder joins an existing reuseport group only when it and every colliding
/// owner requested SO_REUSEPORT on the exact same local address; any other
/// address overlap on the port is rejected with `EADDRINUSE`.
fn register_tcp_bound(endpoint: IpListenEndpoint, reuse_port: bool) -> NetResult {
    if endpoint.port == 0 {
        return Ok(());
    }

    let mut bound_ports = TCP_BOUND_PORTS.lock();
    let entries = bound_ports.entry(endpoint.port).or_default();
    for entry in entries.iter() {
        if listen_addrs_conflict(entry.addr, endpoint.addr)
            && !(reuse_port && entry.reuse_port && entry.addr == endpoint.addr)
        {
            return Err(NetError::AddrInUse);
        }
    }
    entries.push(TcpBoundEntry {
        addr: endpoint.addr,
        reuse_port,
    });
    Ok(())
}

/// Removes one TCP bind registration.
fn unregister_tcp_bound(endpoint: IpListenEndpoint) {
    if endpoint.port == 0 {
        return;
    }
    let mut bound_ports = TCP_BOUND_PORTS.lock();
    let Some(entries) = bound_ports.get_mut(&endpoint.port) else {
        return;
    };
    if let Some(index) = entries.iter().position(|entry| entry.addr == endpoint.addr) {
        entries.swap_remove(index);
    }
    if entries.is_empty() {
        bound_ports.remove(&endpoint.port);
    }
}

/// Returns whether a port is safe for ephemeral TCP allocation.
fn tcp_port_available(port: u16) -> bool {
    // Ephemeral ports are selected conservatively: avoid any port that has a
    // listener or bound socket on any local address.
    LISTEN_TABLE.can_listen(IpListenEndpoint { addr: None, port })
        && !TCP_BOUND_PORTS.lock().contains_key(&port)
}

fn get_ephemeral_port() -> NetResult<u16> {
    allocate_ephemeral_port(tcp_port_available)
}

#[cfg(test)]
mod tests {
    use alloc::boxed::Box;

    use smoltcp::{
        iface::{Config, Interface, PollIngressSingleResult, PollResult},
        phy::{Device, DeviceCapabilities, Loopback, Medium, TxToken},
        time::Instant,
        wire::{HardwareAddress, IpCidr, Ipv4Address, Ipv4Packet, TcpPacket},
    };

    use super::*;

    struct TcpPair([TcpSocket; 2]);

    impl Drop for TcpPair {
        fn drop(&mut self) {
            for socket in &self.0 {
                socket.with_smol_socket(|socket| socket.abort());
            }
        }
    }

    struct PollRequestHook;

    impl Drop for PollRequestHook {
        fn drop(&mut self) {
            crate::POLL_REQUEST_HOOK.with(|hook| *hook.borrow_mut() = None);
        }
    }

    fn poll_tcp_pair(interface: &mut Interface, device: &mut impl Device, now: Instant) {
        let mut sockets = SOCKET_SET.inner.lock();
        for _ in 0..32 {
            let ingress = interface.poll_ingress_single(now, device, &mut sockets);
            observe_peer_fins(&sockets);
            let egress = interface.poll_egress(now, device, &mut sockets);
            observe_peer_fins(&sockets);
            if ingress == PollIngressSingleResult::None && egress == PollResult::None {
                return;
            }
        }
        panic!("TCP pair did not become idle");
    }

    // Every test interface drives the global socket set. Serialize these
    // fixtures so another interface cannot consume a packet under test.
    static LOOPBACK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    struct Wire {
        device: Loopback,
        blocked: bool,
        flags: Vec<(bool, bool)>,
    }

    struct Tap<'a>(<Loopback as Device>::TxToken<'a>, &'a mut Vec<(bool, bool)>);

    impl TxToken for Tap<'_> {
        fn consume<R, F: FnOnce(&mut [u8]) -> R>(self, len: usize, f: F) -> R {
            self.0.consume(len, |bytes| {
                let result = f(bytes);
                let ip = Ipv4Packet::new_checked(&*bytes).unwrap();
                let tcp = TcpPacket::new_checked(ip.payload()).unwrap();
                self.1.push((tcp.fin(), tcp.rst()));
                result
            })
        }
    }

    impl Device for Wire {
        type RxToken<'a> = <Loopback as Device>::RxToken<'a>;
        type TxToken<'a> = Tap<'a>;

        fn receive(&mut self, now: Instant) -> Option<(Self::RxToken<'_>, Tap<'_>)> {
            let (rx, tx) = self.device.receive(now)?;
            Some((rx, Tap(tx, &mut self.flags)))
        }

        fn transmit(&mut self, now: Instant) -> Option<Tap<'_>> {
            if self.blocked {
                return None;
            }
            Some(Tap(self.device.transmit(now)?, &mut self.flags))
        }

        fn capabilities(&self) -> DeviceCapabilities {
            self.device.capabilities()
        }
    }

    fn init_poll_service() {
        crate::SERVICE.call_once(|| {
            let routes = Arc::new(ax_sync::RawSpinRwLock::new(crate::RouteTable::new()));
            let control = crate::NET_CONTROL.call_once(|| {
                Arc::new(crate::NetControl::new(
                    Vec::new(),
                    routes.clone(),
                    Vec::new(),
                ))
            });
            ax_sync::Mutex::new(crate::Service::new(
                crate::Router::new(routes),
                control.clone(),
            ))
        });
    }

    fn set_linger(socket: &TcpSocket, seconds: Option<u32>) {
        socket
            .set_option(SetSocketOption::Linger(&TcpLinger {
                enabled: seconds.is_some(),
                seconds: seconds.unwrap_or_default(),
            }))
            .unwrap();
    }

    fn error(socket: &TcpSocket) -> i32 {
        let mut err = 0;
        socket.get_option(GetSocketOption::Error(&mut err)).unwrap();
        err
    }

    fn reap(handle: SocketHandle, now: Instant, expected_live: bool) {
        let mut sockets = SOCKET_SET.inner.lock();
        crate::orphan::reap_orphans(now, &mut sockets);
        assert_eq!(sockets.iter().any(|(h, _)| h == handle), expected_live);
    }

    #[test]
    fn zero_linger_retries_reset_and_reports_it_once() {
        let _guard = LOOPBACK.lock().unwrap();
        for mode in 0..4 {
            let ([peer, closing], mut iface, mut wire, now) = connected_pair();
            set_linger(&closing, Some(0));
            match mode {
                1 => {
                    peer.with_smol_socket(|s| s.send_slice(b"unread").unwrap());
                    poll_tcp_pair(&mut iface, &mut wire, now);
                    assert_eq!(closing.recv_available().unwrap(), 6);
                }
                2 => {
                    closing.with_smol_socket(|s| s.send_slice(b"pending").unwrap());
                }
                3 => {
                    closing.with_smol_socket(|s| s.send_slice(b"data").unwrap());
                    poll_tcp_pair(&mut iface, &mut wire, now);
                }
                _ => {}
            }
            wire.flags.clear();
            let handle = closing.handle;
            let first = Arc::new(closing);
            let last = first.clone();
            drop(first);
            assert_eq!(
                last.with_smol_socket(|s| s.state()),
                smol::State::Established
            );
            assert!(Arc::into_inner(last).unwrap().into_linger().is_none());
            wire.blocked = true;
            iface.poll_egress(now, &mut wire, &mut SOCKET_SET.inner.lock());
            reap(handle, now, true);
            assert!(wire.flags.is_empty());
            wire.blocked = false;
            iface.poll_egress(now, &mut wire, &mut SOCKET_SET.inner.lock());
            reap(handle, now, false);
            poll_tcp_pair(&mut iface, &mut wire, now);
            assert_eq!(wire.flags, [(false, true)]);
            assert!(peer.poll().contains(IoEvents::ERR));
            let recv = || peer.try_recv(&mut [0; 4][..], &mut RecvOptions::default());
            let send = || peer.try_send(&b"x"[..], &mut SendOptions::default());
            match mode {
                1 => assert_eq!(error(&peer), syscalls::Errno::ECONNRESET.into_raw()),
                2 => assert_eq!(send(), Err(NetError::ConnectionReset)),
                _ => {
                    if mode == 3 {
                        assert_eq!(recv(), Ok(4));
                    }
                    assert_eq!(recv(), Err(NetError::ConnectionReset));
                }
            }
            assert_eq!(error(&peer), 0);
            assert_eq!(recv(), Ok(0));
            assert_eq!(send(), Err(NetError::BrokenPipe));
            assert!(!peer.poll().contains(IoEvents::ERR));
        }
        let ([peer, closing], ..) = connected_pair();
        let handle = closing.handle;
        set_linger(&closing, Some(0));
        drop(closing);
        reap(handle, Instant::from_secs(60), false);
        peer.with_smol_socket(|s| s.abort());
    }

    #[test]
    fn linger_fin_wait_ends_on_ack_or_deadline_without_reset() {
        let _guard = LOOPBACK.lock().unwrap();
        init_poll_service();
        for (seconds, nonblock, stall) in [
            (None, false, false),
            (Some(1), false, false),
            (Some(1), false, true),
            (Some(1), true, false),
        ] {
            let ([peer, closing], mut iface, mut wire, now) = connected_pair();
            set_linger(&closing, Some(7));
            set_linger(&closing, seconds);
            let mut value = TcpLinger::default();
            closing
                .get_option(GetSocketOption::Linger(&mut value))
                .unwrap();
            assert_eq!(value.enabled, seconds.is_some());
            assert_eq!(value.seconds, seconds.unwrap_or(7));
            closing
                .set_option(SetSocketOption::NonBlocking(&nonblock))
                .unwrap();
            if stall {
                closing.with_smol_socket(|s| s.send_slice(&[1; 40]).unwrap());
                poll_tcp_pair(&mut iface, &mut wire, now);
                assert_eq!(closing.with_smol_socket(|s| s.send_queue()), 8);
            }
            wire.flags.clear();
            let handle = closing.handle;
            if let Some((timeout, wait)) = closing.into_linger() {
                assert_eq!(seconds, Some(1));
                assert!(!nonblock);
                assert_eq!(timeout, core::time::Duration::from_secs(1));
                let mut wait = core::pin::pin!(wait);
                let mut cx = core::task::Context::from_waker(Waker::noop());
                assert!(wait.as_mut().poll(&mut cx).is_pending());
                poll_tcp_pair(&mut iface, &mut wire, now);
                crate::drain_deferred_poll_wakes();
                if stall {
                    // The window is still shut at the OS deadline. Cancellation
                    // must leave the unacknowledged bytes with an orphan.
                    poll_tcp_pair(&mut iface, &mut wire, Instant::from_secs(1));
                    assert!(wait.as_mut().poll(&mut cx).is_pending());
                } else {
                    assert_eq!(wait.as_mut().poll(&mut cx), core::task::Poll::Ready(Ok(())));
                }
            } else {
                assert!(nonblock || seconds.is_none());
            }
            let now = if stall { Instant::from_secs(1) } else { now };
            reap(handle, now, true);
            if stall {
                assert_eq!(
                    peer.try_recv(&mut [0; 32][..], &mut RecvOptions::default()),
                    Ok(32)
                );
            }
            poll_tcp_pair(&mut iface, &mut wire, now);
            if stall {
                assert_eq!(
                    peer.try_recv(&mut [0; 8][..], &mut RecvOptions::default()),
                    Ok(8)
                );
                poll_tcp_pair(&mut iface, &mut wire, now);
            }
            assert!(wire.flags.contains(&(true, false)));
            assert!(!wire.flags.iter().any(|f| f.1));
            assert_eq!(
                peer.try_recv(&mut [0; 1][..], &mut RecvOptions::default()),
                Ok(0)
            );
            assert_eq!(error(&peer), 0);
            let other = peer.handle;
            drop(peer);
            poll_tcp_pair(&mut iface, &mut wire, now);
            reap(other, now, false);
            reap(handle, Instant::from_secs(60), false);
        }
    }

    #[test]
    fn linger_accept_inherits_and_unconnected_close_sends_nothing() {
        let _guard = LOOPBACK.lock().unwrap();
        init_poll_service();
        let listener = TcpSocket::new();
        set_linger(&listener, Some(0));
        listener.listen(2).unwrap();
        let endpoint = listener.bound_endpoint().unwrap();
        let now = Instant::from_secs(0);
        let address = Ipv4Address::new(127, 0, 0, 1);
        let mut wire = Wire {
            device: Loopback::new(Medium::Ip),
            blocked: false,
            flags: Vec::new(),
        };
        let mut iface = Interface::new(Config::new(HardwareAddress::Ip), &mut wire, now);
        iface.update_ip_addrs(|a| a.push(IpCidr::new(address.into(), 8)).unwrap());
        let peer = TcpSocket::new();
        peer.with_smol_socket(|s| {
            s.connect(iface.context(), (address, endpoint.port), 32109)
                .unwrap()
        });
        LISTEN_TABLE.incoming_tcp_packet(
            (address, 32109).into(),
            (address, endpoint.port).into(),
            &mut SOCKET_SET.inner.lock(),
        );
        poll_tcp_pair(&mut iface, &mut wire, now);
        let child = listener.try_accept().unwrap();
        set_linger(&listener, Some(3));
        let mut value = TcpLinger::default();
        child
            .get_option(GetSocketOption::Linger(&mut value))
            .unwrap();
        assert_eq!(
            value,
            TcpLinger {
                enabled: true,
                seconds: 0
            }
        );
        let idle = TcpSocket::new();
        set_linger(&idle, Some(0));
        set_linger(&listener, Some(0));
        wire.flags.clear();
        drop(idle);
        drop(listener);
        assert!(LISTEN_TABLE.can_listen(endpoint));
        poll_tcp_pair(&mut iface, &mut wire, now);
        assert!(wire.flags.is_empty());
        drop(child);
        poll_tcp_pair(&mut iface, &mut wire, now);
        assert_eq!(wire.flags, [(false, true)]);
        crate::orphan::reap_orphans(now, &mut SOCKET_SET.inner.lock());
        let udp = crate::udp::UdpSocket::new();
        assert_eq!(
            udp.get_option(GetSocketOption::Linger(&mut value)),
            Err(NetError::ProtocolOptionUnsupported)
        );
        assert_eq!(
            udp.set_option(SetSocketOption::Linger(&value)),
            Err(NetError::ProtocolOptionUnsupported)
        );
    }

    #[test]
    fn linger_shutdown_preserves_eof_after_time_wait() {
        let _guard = LOOPBACK.lock().unwrap();
        let ([reader, peer], mut iface, mut wire, now) = connected_pair();
        set_linger(&reader, Some(0));
        reader.shutdown(Shutdown::Write).unwrap();
        poll_tcp_pair(&mut iface, &mut wire, now);
        assert_eq!(
            reader.with_smol_socket(|s| s.state()),
            smol::State::FinWait2
        );
        drop(peer);
        poll_tcp_pair(&mut iface, &mut wire, now);
        assert_eq!(
            reader.with_smol_socket(|s| s.state()),
            smol::State::TimeWait
        );
        poll_tcp_pair(&mut iface, &mut wire, Instant::from_secs(61));
        assert_eq!(reader.with_smol_socket(|s| s.state()), smol::State::Closed);
        assert_eq!(
            reader.try_recv(&mut [0; 1][..], &mut RecvOptions::default()),
            Ok(0)
        );
        assert_eq!(error(&reader), 0);
        drop(reader);
        crate::orphan::reap_orphans(Instant::from_secs(61), &mut SOCKET_SET.inner.lock());
        assert!(!wire.flags.iter().any(|f| f.1));
    }

    fn connected_pair() -> ([TcpSocket; 2], Interface, Wire, Instant) {
        let pair = [TcpSocket::new(), TcpSocket::new()];
        let [receiver, sender] = &pair;
        for socket in &pair {
            socket.with_smol_socket(|socket| {
                *socket = smol::Socket::new(
                    smol::SocketBuffer::new(vec![0; 32]),
                    smol::SocketBuffer::new(vec![0; 64]),
                );
                socket.set_nagle_enabled(false);
                socket.set_ack_delay(None);
            });
        }

        let now = Instant::from_millis(0);
        let address = Ipv4Address::new(127, 0, 0, 1);
        let mut device = Wire {
            device: Loopback::new(Medium::Ip),
            blocked: false,
            flags: Vec::new(),
        };
        let mut interface = Interface::new(Config::new(HardwareAddress::Ip), &mut device, now);
        interface.update_ip_addrs(|addrs| addrs.push(IpCidr::new(address.into(), 8)).unwrap());
        receiver.with_smol_socket(|socket| socket.listen((address, 32100)).unwrap());
        sender.with_smol_socket(|socket| {
            socket
                .connect(interface.context(), (address, 32100), 32101)
                .unwrap();
        });
        poll_tcp_pair(&mut interface, &mut device, now);
        receiver.state.set(State::Connected);
        sender.state.set(State::Connected);
        device.flags.clear();
        (pair, interface, device, now)
    }

    #[test]
    fn consuming_receive_window_publishes_progress_after_an_early_poll() {
        let _guard = LOOPBACK.lock().unwrap();
        let (sockets, mut interface, mut device, now) = connected_pair();
        let pair = TcpPair(sockets);
        let [receiver, sender] = &pair.0;
        sender.with_smol_socket(|socket| assert_eq!(socket.send_slice(&[0x5a; 40]), Ok(40)));
        poll_tcp_pair(&mut interface, &mut device, now);
        assert_eq!(receiver.with_smol_socket(|socket| socket.recv_queue()), 32);
        assert_eq!(sender.with_smol_socket(|socket| socket.send_queue()), 8);

        // Finish every requested generation synchronously. In particular, the
        // request at try_recv entry is fully consumed before it frees RX space.
        // Keep protocol time fixed so neither retransmit nor persist can help.
        let runtime = crate::poll_runtime::ProtocolPollRuntime::new();
        crate::POLL_REQUEST_HOOK.with(|hook| {
            *hook.borrow_mut() = Some(Box::new(move || {
                let generation = runtime.request();
                poll_tcp_pair(&mut interface, &mut device, now);
                runtime.complete(generation);
                assert!(!runtime.finish_cycle(|| false));
            }));
        });
        let _hook = PollRequestHook;

        let mut data = [0; 32];
        assert_eq!(
            receiver.try_recv(&mut data[..], &mut RecvOptions::default()),
            Ok(32)
        );
        assert_eq!(data, [0x5a; 32]);
        // No subsequent recv or timer tick may be required to advertise space
        // and let the peer deliver the bytes held behind the closed window.
        assert_eq!(receiver.with_smol_socket(|socket| socket.recv_queue()), 8);
        assert_eq!(sender.with_smol_socket(|socket| socket.send_queue()), 0);
        let mut tail = [0; 8];
        assert_eq!(
            receiver.try_recv(&mut tail[..], &mut RecvOptions::default()),
            Ok(8)
        );
        assert_eq!(tail, [0x5a; 8]);
    }

    #[test]
    fn half_shutdown_keeps_connected_public_state() {
        for how in [Shutdown::Read, Shutdown::Write] {
            let socket = TcpSocket::new();
            socket.state.set(State::Connected);

            socket.shutdown(how).unwrap();

            assert_eq!(socket.state.get(), State::Connected);
        }
    }
    #[test]
    fn linger_peer_fin_then_reset_preserves_eof_and_epipe() {
        let _guard = LOOPBACK.lock().unwrap();
        let epipe = syscalls::Errno::EPIPE.into_raw();
        for unread in [false, true] {
            for mode in 0..5 {
                let ([reader, peer], mut iface, mut wire, now) = connected_pair();
                if unread {
                    peer.with_smol_socket(|s| s.send_slice(b"Z").unwrap());
                }
                peer.shutdown(Shutdown::Write).unwrap();
                poll_tcp_pair(&mut iface, &mut wire, now);
                assert_eq!(
                    reader.with_smol_socket(|s| s.state()),
                    smol::State::CloseWait
                );
                set_linger(&peer, Some(0));
                let peer_handle = peer.handle;
                drop(peer);
                poll_tcp_pair(&mut iface, &mut wire, now);
                reap(peer_handle, now, false);
                assert_eq!(reader.with_smol_socket(|s| s.state()), smol::State::Closed);

                let recv_one = || {
                    let mut buf = [0u8; 4];
                    let res = reader.try_recv(&mut buf[..], &mut RecvOptions::default());
                    (res, buf[0])
                };
                let send_one = || reader.try_send(&b"x"[..], &mut SendOptions::default());

                match mode {
                    0 => {
                        // poll_then_read: poll must report ERR|HUP and never pollute read2
                        let ev = reader.poll();
                        assert!(ev.contains(
                            IoEvents::IN | IoEvents::OUT | IoEvents::ERR | IoEvents::HUP
                        ));
                        if unread {
                            assert_eq!(recv_one(), (Ok(1), b'Z'));
                        } else {
                            assert_eq!(recv_one().0, Ok(0));
                        }
                        assert_eq!(recv_one().0, Ok(0));
                        assert_eq!(send_one(), Err(NetError::BrokenPipe));
                        assert_eq!(error(&reader), 0);
                    }
                    1 => {
                        // direct_read
                        if unread {
                            assert_eq!(recv_one(), (Ok(1), b'Z'));
                        } else {
                            assert_eq!(recv_one().0, Ok(0));
                        }
                        assert_eq!(recv_one().0, Ok(0));
                        assert_eq!(send_one(), Err(NetError::BrokenPipe));
                        assert_eq!(error(&reader), 0);
                    }
                    2 => {
                        // direct_write
                        assert_eq!(send_one(), Err(NetError::BrokenPipe));
                        if unread {
                            assert_eq!(recv_one(), (Ok(1), b'Z'));
                        } else {
                            assert_eq!(recv_one().0, Ok(0));
                        }
                        assert_eq!(recv_one().0, Ok(0));
                        assert_eq!(send_one(), Err(NetError::BrokenPipe));
                        assert_eq!(error(&reader), 0);
                    }
                    3 => {
                        // direct_so_error
                        assert_eq!(error(&reader), epipe);
                        let ev = reader.poll();
                        assert!(!ev.contains(IoEvents::ERR));
                        assert!(ev.contains(IoEvents::HUP));
                        if unread {
                            assert_eq!(recv_one(), (Ok(1), b'Z'));
                        } else {
                            assert_eq!(recv_one().0, Ok(0));
                        }
                        assert_eq!(recv_one().0, Ok(0));
                        assert_eq!(send_one(), Err(NetError::BrokenPipe));
                        assert_eq!(error(&reader), 0);
                    }
                    4 => {
                        // read_then_so_error: EOF read must not consume latched EPIPE
                        if unread {
                            assert_eq!(recv_one(), (Ok(1), b'Z'));
                        } else {
                            assert_eq!(recv_one().0, Ok(0));
                        }
                        assert_eq!(recv_one().0, Ok(0));
                        assert_eq!(error(&reader), epipe);
                        assert_eq!(send_one(), Err(NetError::BrokenPipe));
                        assert_eq!(error(&reader), 0);
                    }
                    _ => unreachable!(),
                }
            }
        }

        // Back-to-back FIN and RST queued in the same loopback ingress batch
        // with 1 unread byte still preserves CloseWait -> RST (EOF + EPIPE).
        let ([reader, peer], mut iface, mut wire, now) = connected_pair();
        peer.with_smol_socket(|s| s.send_slice(b"Z").unwrap());
        peer.shutdown(Shutdown::Write).unwrap();
        {
            let mut sockets = SOCKET_SET.inner.lock();
            iface.poll_egress(now, &mut wire, &mut sockets);
        }
        set_linger(&peer, Some(0));
        let peer_handle = peer.handle;
        drop(peer);
        {
            let mut sockets = SOCKET_SET.inner.lock();
            iface.poll_egress(now, &mut wire, &mut sockets);
        }
        poll_tcp_pair(&mut iface, &mut wire, now);
        reap(peer_handle, now, false);
        assert_eq!(reader.with_smol_socket(|s| s.state()), smol::State::Closed);
        let ev = reader.poll();
        assert!(ev.contains(IoEvents::IN | IoEvents::OUT | IoEvents::ERR | IoEvents::HUP));
        let mut buf = [0u8; 4];
        assert_eq!(
            reader.try_recv(&mut buf[..], &mut RecvOptions::default()),
            Ok(1)
        );
        assert_eq!(buf[0], b'Z');
        assert_eq!(
            reader.try_recv(&mut buf[..], &mut RecvOptions::default()),
            Ok(0)
        );
        assert_eq!(
            reader.try_send(&b"x"[..], &mut SendOptions::default()),
            Err(NetError::BrokenPipe)
        );
        assert_eq!(error(&reader), 0);
    }

    #[test]
    fn linger_nofin_reset_matrix_preserves_econnreset() {
        let _guard = LOOPBACK.lock().unwrap();
        for unread in [false, true] {
            for poll_first in [false, true] {
                let ([reader, peer], mut iface, mut wire, now) = connected_pair();
                if unread {
                    peer.with_smol_socket(|s| s.send_slice(b"Z").unwrap());
                    poll_tcp_pair(&mut iface, &mut wire, now);
                }
                set_linger(&peer, Some(0));
                let peer_handle = peer.handle;
                drop(peer);
                poll_tcp_pair(&mut iface, &mut wire, now);
                reap(peer_handle, now, false);

                if poll_first {
                    let ev = reader.poll();
                    assert!(ev.contains(IoEvents::ERR | IoEvents::HUP));
                }
                let mut buf = [0u8; 4];
                if unread {
                    assert_eq!(
                        reader.try_recv(&mut buf[..], &mut RecvOptions::default()),
                        Ok(1)
                    );
                    assert_eq!(buf[0], b'Z');
                }
                assert_eq!(
                    reader.try_recv(&mut buf[..], &mut RecvOptions::default()),
                    Err(NetError::ConnectionReset)
                );
                assert_eq!(
                    reader.try_recv(&mut buf[..], &mut RecvOptions::default()),
                    Ok(0)
                );
                assert_eq!(
                    reader.try_send(&b"x"[..], &mut SendOptions::default()),
                    Err(NetError::BrokenPipe)
                );
                assert_eq!(error(&reader), 0);
            }
        }
    }

    #[test]
    fn linger_shutdown_graceful_and_reset_and_handle_reuse() {
        let _guard = LOOPBACK.lock().unwrap();
        // 1) Peer FIN -> CloseWait -> local SHUT_WR -> LastAck -> peer normal close -> Closed:
        //    must stay graceful EOF with SO_ERROR == 0 and no POLLERR.
        let ([reader, peer], mut iface, mut wire, now) = connected_pair();
        peer.shutdown(Shutdown::Write).unwrap();
        poll_tcp_pair(&mut iface, &mut wire, now);
        assert_eq!(
            reader.with_smol_socket(|s| s.state()),
            smol::State::CloseWait
        );
        reader.shutdown(Shutdown::Write).unwrap();
        let peer_handle = peer.handle;
        drop(peer);
        poll_tcp_pair(&mut iface, &mut wire, now);
        reap(peer_handle, Instant::from_secs(60), false);
        assert_eq!(reader.with_smol_socket(|s| s.state()), smol::State::Closed);
        assert!(!reader.poll().contains(IoEvents::ERR));
        assert_eq!(
            reader.try_recv(&mut [0; 1][..], &mut RecvOptions::default()),
            Ok(0)
        );
        assert_eq!(error(&reader), 0);
        let reused_handle = reader.handle;
        drop(reader);
        assert!(!PEER_FIN_HANDLES.lock().contains(&reused_handle));

        // 2) Local SHUT_WR -> FinWait2 -> peer RST without FIN:
        //    must report ECONNRESET once then EOF.
        let ([reader, peer], mut iface, mut wire, now) = connected_pair();
        reader.shutdown(Shutdown::Write).unwrap();
        poll_tcp_pair(&mut iface, &mut wire, now);
        assert_eq!(
            reader.with_smol_socket(|s| s.state()),
            smol::State::FinWait2
        );
        set_linger(&peer, Some(0));
        let peer_handle = peer.handle;
        drop(peer);
        poll_tcp_pair(&mut iface, &mut wire, now);
        reap(peer_handle, now, false);
        assert!(reader.poll().contains(IoEvents::ERR | IoEvents::HUP));
        assert_eq!(
            reader.try_recv(&mut [0; 1][..], &mut RecvOptions::default()),
            Err(NetError::ConnectionReset)
        );
        assert_eq!(
            reader.try_recv(&mut [0; 1][..], &mut RecvOptions::default()),
            Ok(0)
        );
        assert_eq!(error(&reader), 0);
        drop(reader);

        // 3) Reused handle after a peer-FIN socket must not inherit stale peer-FIN state.
        let ([reader, peer], mut iface, mut wire, now) = connected_pair();
        set_linger(&peer, Some(0));
        let peer_handle = peer.handle;
        drop(peer);
        poll_tcp_pair(&mut iface, &mut wire, now);
        reap(peer_handle, now, false);
        assert_eq!(
            reader.try_recv(&mut [0; 1][..], &mut RecvOptions::default()),
            Err(NetError::ConnectionReset)
        );
    }
}
