"""Python Alert Ingestion Service: subscribes to MQTT alerts and persists to SQLite."""

from __future__ import annotations

import argparse
import queue
import threading
import time
from typing import Any

from src.alerts.mqtt_publisher import AlertPayload
from src.alerts.storage import AlertStore
from src.config import get_config, resolve_path


class AlertIngestionService:
    """Asynchronous MQTT-to-SQLite ingestion worker."""

    def __init__(
        self,
        store: AlertStore,
        broker_host: str = "localhost",
        broker_port: int = 8883,
        topic_prefix: str = "baron/alerts",
        qos: int = 1,
        max_queue_size: int = 1024,
        username: str | None = None,
        password: str | None = None,
        tls_enabled: bool = True,
        ca_cert: str | None = None,
    ) -> None:
        self.store = store
        self.broker_host = broker_host
        self.broker_port = int(broker_port)
        self.topic_filter = f"{topic_prefix.rstrip('/')}/#"
        self.qos = int(qos)
        self.username = username
        self.password = password
        self.tls_enabled = bool(tls_enabled)
        self.ca_cert = ca_cert

        self._queue: queue.Queue[bytes | str | None] = queue.Queue(maxsize=max_queue_size)
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._mqtt_client = None
        self.ingested_count = 0

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "AlertIngestionService":
        a_cfg = cfg.get("alerts", {})
        m_cfg = a_cfg.get("mqtt", {})
        s_cfg = a_cfg.get("sqlite", {})
        i_cfg = a_cfg.get("ingestion", {})

        db_path = resolve_path(s_cfg.get("db_path", "artifacts/alerts.db"), ensure_parent=True)
        store = AlertStore(db_path=db_path, wal_mode=bool(s_cfg.get("wal_mode", True)))
        return cls(
            store=store,
            broker_host=str(m_cfg.get("broker_host", "localhost")),
            broker_port=int(m_cfg.get("broker_port", 8883)),
            topic_prefix=str(m_cfg.get("topic_prefix", "baron/alerts")),
            qos=int(m_cfg.get("qos", 1)),
            max_queue_size=int(i_cfg.get("max_queue_size", 1024)),
            username=m_cfg.get("username"),
            password=m_cfg.get("password"),
            tls_enabled=bool(m_cfg.get("tls_enabled", True)),
            ca_cert=m_cfg.get("ca_cert"),
        )

    def ingest_raw(self, raw_message: bytes | str) -> int:
        """Parse a single JSON alert message and persist it to SQLite immediately."""
        ingested_ts = time.time()
        payload = AlertPayload.from_json(raw_message)
        box = payload.patch_box
        patch_tuple = (
            int(box[0]) if len(box) > 0 else 0,
            int(box[1]) if len(box) > 1 else 0,
            int(box[2]) if len(box) > 2 else 16,
            int(box[3]) if len(box) > 3 else 16,
        )
        row_id = self.store.insert_alert(
            event_id=payload.event_id,
            camera_id=payload.camera_id,
            score=payload.score,
            threshold=payload.threshold,
            patch_box=patch_tuple,
            frame_index=payload.frame_index,
            created_ts=payload.created_ts,
            ingested_ts=ingested_ts,
            metadata=payload.metadata,
        )
        self.ingested_count += 1
        return row_id

    def enqueue(self, raw_message: bytes | str) -> None:
        """Enqueue a raw JSON alert payload for background persistence."""
        self._queue.put_nowait(raw_message)

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                item = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if item is None:
                self._queue.task_done()
                break
            try:
                self.ingest_raw(item)
            except Exception:
                pass
            finally:
                self._queue.task_done()

    def start(self, connect_mqtt: bool = True) -> bool:
        """Start background SQLite ingestion worker and optional MQTT subscriber."""
        self._stop_event.clear()
        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker_thread.start()

        if not connect_mqtt:
            return True

        try:
            import paho.mqtt.client as mqtt

            def _on_connect(client, userdata, flags, reason_code, properties=None):
                client.subscribe(self.topic_filter, qos=self.qos)

            def _on_message(client, userdata, msg):
                try:
                    self.enqueue(msg.payload)
                except queue.Full:
                    pass

            client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="baron-ingestion-svc")
            if self.username:
                client.username_pw_set(self.username, self.password)
            if self.tls_enabled:
                from pathlib import Path

                if self.ca_cert and Path(self.ca_cert).exists():
                    client.tls_set(ca_certs=self.ca_cert)
                else:
                    client.tls_set()
            client.on_connect = _on_connect
            client.on_message = _on_message
            client.connect(self.broker_host, self.broker_port, keepalive=60)
            client.loop_start()
            self._mqtt_client = client
            return True
        except Exception:
            return False

    def flush(self) -> None:
        """Wait until all currently queued messages are persisted."""
        self._queue.join()

    def stop(self) -> None:
        """Gracefully drain queue and stop MQTT subscriber & worker thread."""
        if self._mqtt_client is not None:
            try:
                self._mqtt_client.loop_stop()
                self._mqtt_client.disconnect()
            finally:
                self._mqtt_client = None

        self._stop_event.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=5.0)
            self._worker_thread = None


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Baron Alert Ingestion Service.")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()

    cfg = get_config(args.config)
    svc = AlertIngestionService.from_config(cfg)
    mqtt_ok = svc.start(connect_mqtt=True)
    print(
        f"AlertIngestionService started (topic={svc.topic_filter}, "
        f"db={svc.store.db_path}, mqtt_connected={mqtt_ok}). Press Ctrl+C to stop."
    )
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nStopping AlertIngestionService...")
        svc.stop()


if __name__ == "__main__":
    main()
