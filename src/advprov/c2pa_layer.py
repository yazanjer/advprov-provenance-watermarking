"""C2PA soft-binding provenance layer (CPU).

For every watermarked image a signed C2PA manifest is built with c2pa-python: an action assertion
(c2pa.watermarked), a soft-binding assertion (c2pa.soft-binding) whose algorithm is the experimental,
unregistered identifier ``ALG`` and whose value is the embedded 32-bit identifier, and the standard
hard binding computed by the SDK. The signed manifest store is kept in a local resolver keyed by the
identifier (no hosted service). Recovery after an attack or a platform round trip = decode identifier
-> look it up -> the stored manifest validates (signature + its own integrity) and its soft-binding
value equals the decoded identifier. Signing uses a test certificate chain generated for this study.
"""
from __future__ import annotations

import datetime as dt
import io
import json
from pathlib import Path
from typing import Dict, Optional

ALG = "org.example.advprov.wavelet64.v1"  # experimental algorithm identifier (not registered with C2PA)


def make_test_chain(out: Path) -> Dict[str, str]:
    """Self-generated ES256 CA + signing certificate (test use only)."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    out.mkdir(parents=True, exist_ok=True)
    now = dt.datetime.now(dt.timezone.utc)
    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "AdvProv Test Root CA"),
                         x509.NameAttribute(NameOID.ORGANIZATION_NAME, "AdvProv study (test)")])
    ca = (x509.CertificateBuilder().subject_name(ca_name).issuer_name(ca_name).public_key(ca_key.public_key())
          .serial_number(x509.random_serial_number()).not_valid_before(now - dt.timedelta(days=1))
          .not_valid_after(now + dt.timedelta(days=3650))
          .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
          .add_extension(x509.KeyUsage(digital_signature=False, content_commitment=False, key_encipherment=False,
                                       data_encipherment=False, key_agreement=False, key_cert_sign=True,
                                       crl_sign=True, encipher_only=False, decipher_only=False), critical=True)
          .sign(ca_key, hashes.SHA256()))
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "AdvProv Test Signer"),
                      x509.NameAttribute(NameOID.ORGANIZATION_NAME, "AdvProv study (test)")])
    leaf = (x509.CertificateBuilder().subject_name(name).issuer_name(ca_name).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - dt.timedelta(days=1))
            .not_valid_after(now + dt.timedelta(days=730))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.KeyUsage(digital_signature=True, content_commitment=False, key_encipherment=False,
                                         data_encipherment=False, key_agreement=False, key_cert_sign=False,
                                         crl_sign=False, encipher_only=False, decipher_only=False), critical=True)
            .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.EMAIL_PROTECTION]), critical=False)
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
            .sign(ca_key, hashes.SHA256()))
    pem = lambda c: c.public_bytes(serialization.Encoding.PEM).decode()
    chain = pem(leaf) + pem(ca)
    pkey = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                             serialization.NoEncryption()).decode()
    (out / "chain.pem").write_text(chain)
    (out / "ca.pem").write_text(pem(ca))
    (out / "signer.key").write_text(pkey)
    return {"chain": chain, "key": pkey, "ca": pem(ca)}


def manifest_def(ident: int) -> dict:
    return {
        "claim_generator_info": [{"name": "advprov", "version": "0.1.0"}],
        "title": f"advprov-{ident}",
        "assertions": [
            {"label": "c2pa.actions", "data": {"actions": [{"action": "c2pa.created", "digitalSourceType": "http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture"}, {"action": "c2pa.watermarked",
                                                             "softwareAgent": {"name": "advprov"}}]}},
            {"label": "c2pa.soft-binding", "data": {"alg": ALG, "blocks": [
                {"scope": {}, "value": f"{int(ident):08x}"}]}},
        ],
    }


class LocalResolver:
    """identifier -> signed asset bytes (the manifest store travels with the original signed PNG)."""

    def __init__(self, chain: str, key: str, ca: str):
        import c2pa
        self.c2pa = c2pa
        info = c2pa.C2paSignerInfo(alg=b"es256", sign_cert=chain.encode(), private_key=key.encode(), ta_url=None)
        self.signer = c2pa.Signer.from_info(info)
        self.ca = ca
        self.store: Dict[int, bytes] = {}

    def register(self, ident: int, png_bytes: bytes) -> None:
        b = self.c2pa.Builder(json.dumps(manifest_def(ident)))
        src, dst = io.BytesIO(png_bytes), io.BytesIO()
        b.sign(self.signer, "image/png", src, dst)
        self.store[int(ident)] = dst.getvalue()

    def resolve_and_validate(self, ident: Optional[int]) -> dict:
        """Returns {'found', 'signature_ok', 'binding_matches', 'validation_state'} for a decoded identifier."""
        if ident is None or int(ident) not in self.store:
            return {"found": False, "signature_ok": False, "binding_matches": False, "validation_state": None}
        r = self.c2pa.Reader("image/png", io.BytesIO(self.store[int(ident)]))
        man = r.get_active_manifest() or {}
        state = r.get_validation_state()
        res = r.get_validation_results() or {}
        failures = json.dumps(res).lower()
        sig_ok = "claimsignature.mismatch" not in failures and "signingcredential.invalid" not in failures \
            and "assertion.hashedurl.mismatch" not in failures
        sb = [a for a in man.get("assertions", []) if a.get("label", "").startswith("c2pa.soft-binding")]
        val = sb[0]["data"]["blocks"][0]["value"] if sb else None
        return {"found": True, "signature_ok": bool(sig_ok), "binding_matches": val == f"{int(ident):08x}",
                "validation_state": state, "alg": sb[0]["data"].get("alg") if sb else None}
