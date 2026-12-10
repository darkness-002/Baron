"""TLS certificate generation & verification helpers for Flower SuperLink/SuperNode."""

from __future__ import annotations

import datetime
import ipaddress
import subprocess
from pathlib import Path
from typing import Any

from src.config import resolve_path


def generate_self_signed_tls_certs(
    certs_dir: str | Path = "artifacts/certs",
    san_ips: tuple[str, ...] = ("127.0.0.1",),
    san_dns: tuple[str, ...] = ("localhost", "superlink"),
    days: int = 365,
) -> dict[str, Path]:
    """Generate CA, server cert, and server key for Flower TLS SuperLink/SuperNode.

    Uses ``cryptography`` if available, falling back to ``openssl`` CLI.
    """
    out_dir = resolve_path(certs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ca_cert = out_dir / "ca.crt"
    ca_key = out_dir / "ca.key"
    server_cert = out_dir / "server.crt"
    server_key = out_dir / "server.key"

    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import NameOID

        now = datetime.datetime.now(datetime.timezone.utc)
        ca_priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Baron-FL-CA")])
        ca_obj = (
            x509.CertificateBuilder()
            .subject_name(ca_name)
            .issuer_name(ca_name)
            .public_key(ca_priv.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(minutes=5))
            .not_valid_after(now + datetime.timedelta(days=days))
            .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
            .sign(ca_priv, hashes.SHA256())
        )

        srv_priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        srv_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Baron-SuperLink")])
        san_entries: list[x509.GeneralName] = [x509.DNSName(d) for d in san_dns]
        san_entries.extend(x509.IPAddress(ipaddress.ip_address(ip)) for ip in san_ips)
        srv_obj = (
            x509.CertificateBuilder()
            .subject_name(srv_name)
            .issuer_name(ca_name)
            .public_key(srv_priv.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(minutes=5))
            .not_valid_after(now + datetime.timedelta(days=days))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
            .sign(ca_priv, hashes.SHA256())
        )

        ca_key.write_bytes(
            ca_priv.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            )
        )
        ca_cert.write_bytes(ca_obj.public_bytes(serialization.Encoding.PEM))
        server_key.write_bytes(
            srv_priv.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            )
        )
        server_cert.write_bytes(srv_obj.public_bytes(serialization.Encoding.PEM))
    except ImportError:
        # OpenSSL CLI fallback
        subprocess.run(
            ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
             "-keyout", str(ca_key), "-out", str(ca_cert),
             "-days", str(days), "-subj", "/CN=Baron-FL-CA"],
            check=True,
        )
        subprocess.run(
            ["openssl", "req", "-newkey", "rsa:2048", "-nodes",
             "-keyout", str(server_key), "-out", str(out_dir / "server.csr"),
             "-subj", "/CN=localhost"],
            check=True,
        )
        subprocess.run(
            ["openssl", "x509", "-req", "-in", str(out_dir / "server.csr"),
             "-CA", str(ca_cert), "-CAkey", str(ca_key), "-CAcreateserial",
             "-out", str(server_cert), "-days", str(days)],
            check=True,
        )

    return {
        "ca_cert": ca_cert,
        "ca_key": ca_key,
        "server_cert": server_cert,
        "server_key": server_key,
    }


def format_tls_cli_commands(cfg: dict[str, Any], num_clients: int = 3) -> dict[str, Any]:
    """Build exact flower-superlink and flower-supernode CLI commands using TLS."""
    fl_cfg = cfg.get("federated", {})
    tls_cfg = fl_cfg.get("tls", {})
    addr = fl_cfg.get("superlink_address", "127.0.0.1:9092")
    ca_cert = tls_cfg.get("ca_cert", "artifacts/certs/ca.crt")
    srv_cert = tls_cfg.get("server_cert", "artifacts/certs/server.crt")
    srv_key = tls_cfg.get("server_key", "artifacts/certs/server.key")

    superlink_cmd = (
        f"flower-superlink "
        f"--ssl-ca-certfile {ca_cert} "
        f"--ssl-certfile {srv_cert} "
        f"--ssl-keyfile {srv_key}"
    )
    supernode_cmds = [
        (
            f"flower-supernode --root-certificates {ca_cert} "
            f"--superlink {addr} "
            f'--node-config="partition-id={cid} num-partitions={num_clients}"'
        )
        for cid in range(num_clients)
    ]
    return {"superlink": superlink_cmd, "supernodes": supernode_cmds}
