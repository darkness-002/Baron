"""MQTT alert publisher with per-camera cooldown debouncing."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Callable


@dataclass
class AlertPayload:
    """JSON-serializable anomaly alert message emitted by edge nodes."""

    event_id: str
    camera_id: str
    score: float
    threshold: float
    patch_box: list[int]  # [y, x, h, w]
    frame_index: int
    created_ts: float
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        camera_id: str,
        score: float,
        threshold: float,
        patch_box: tuple[int, int, int, int],
        frame_index: int,
        metadata: dict[str, Any] | None = None,
    ) -> "AlertPayload":
        return cls(
            event_id=str(uuid.uuid4()),
            camera_id=camera_id,
            score=float(score),
            threshold=float(threshold),
            patch_box=[int(v) for v in patch_box],
            frame_index=int(frame_index),
            created_ts=time.time(),
            metadata=metadata or {},
        )

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, raw: str | bytes) -> "AlertPayload":
        data = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
        return cls(
            event_id=str(data["event_id"]),
            camera_id=str(data["camera_id"]),
            score=float(data["score"]),
            threshold=float(data["threshold"]),
            patch_box=[int(v) for v in data.get("patch_box", [0, 0, 16, 16])],
            frame_index=int(data.get("frame_index", 0)),
            created_ts=float(data.get("created_ts", time.time())),
            metadata=dict(data.get("metadata", {})),
        )


class MQTTAlertPublisher:
    """Publishes AlertPayload messages to an MQTT broker (with optional local sink)."""

    def __init__(
        self,
        broker_host: str = "localhost",
        broker_port: int = 8883,
        topic_prefix: str = "baron/alerts",
        qos: int = 1,
        retain: bool = False,
        cooldown_seconds: float = 5.0,
        client_id_prefix: str = "baron-edge",
        username: str | None = None,
        password: str | None = None,
        tls_enabled: bool = True,
        ca_cert: str | None = None,
        local_sink: Callable[[AlertPayload], None] | None = None,
    ) -> None:
        self.broker_host = broker_host
        self.broker_port = int(broker_port)
        self.topic_prefix = topic_prefix.rstrip("/")
        self.qos = int(qos)
        self.retain = bool(retain)
        self.cooldown_seconds = float(cooldown_seconds)
        self.client_id = f"{client_id_prefix}-{uuid.uuid4().hex[:8]}"
        self.username = username
        self.password = password
        self.tls_enabled = bool(tls_enabled)
        self.ca_cert = ca_cert
        self.local_sink = local_sink

        self._client = None
        self._connected = False
        self._last_sent: dict[str, float] = {}

    @classmethod
    def from_config(
        cls,
        cfg: dict[str, Any],
        local_sink: Callable[[AlertPayload], None] | None = None,
    ) -> "MQTTAlertPublisher":
        m_cfg = cfg.get("alerts", {}).get("mqtt", {})
        return cls(
            broker_host=str(m_cfg.get("broker_host", "localhost")),
            broker_port=int(m_cfg.get("broker_port", 8883)),
            topic_prefix=str(m_cfg.get("topic_prefix", "baron/alerts")),
            qos=int(m_cfg.get("qos", 1)),
            retain=bool(m_cfg.get("retain", False)),
            cooldown_seconds=float(m_cfg.get("cooldown_seconds", 5.0)),
            client_id_prefix=str(m_cfg.get("client_id_prefix", "baron-edge")),
            username=m_cfg.get("username"),
            password=m_cfg.get("password"),
            tls_enabled=bool(m_cfg.get("tls_enabled", True)),
            ca_cert=m_cfg.get("ca_cert"),
            local_sink=local_sink,
        )

    def connect(self) -> bool:
        """Attempt non-fatal TLS connection to MQTT broker."""
        try:
            from pathlib import Path
            import paho.mqtt.client as mqtt

            client = mqtt.Client(
                mqtt.CallbackAPIVersion.VERSION2, client_id=self.client_id
            )
            if self.username:
                client.username_pw_set(self.username, self.password)
            if self.tls_enabled:
                if self.ca_cert and Path(self.ca_cert).exists():
                    client.tls_set(ca_certs=self.ca_cert)
                else:
                    client.tls_set()
            client.connect(self.broker_host, self.broker_port, keepalive=60)
            client.loop_start()
            self._client = client
            self._connected = True
            return True
        except Exception:
            self._connected = False
            return False

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.loop_stop()
                self._client.disconnect()
            finally:
                self._client = None
                self._connected = False

    def publish(self, payload: AlertPayload, bypass_cooldown: bool = False) -> bool:
        """Publish an alert if outside cooldown window; returns True if emitted."""
        now = time.monotonic()
        last = self._last_sent.get(payload.camera_id)
        if not bypass_cooldown and last is not None and (now - last) < self.cooldown_seconds:
            return False

        self._last_sent[payload.camera_id] = now
        emitted = False

        if self._connected and self._client is not None:
            topic = f"{self.topic_prefix}/{payload.camera_id}"
            info = self._client.publish(
                topic, payload.to_json(), qos=self.qos, retain=self.retain
            )
            if self.qos > 0:
                info.wait_for_publish(timeout=2.0)
            emitted = True

        if self.local_sink is not None:
            self.local_sink(payload)
            emitted = True

        return emitted
