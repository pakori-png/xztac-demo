"""Policy enforcement points. Each environment logs requests in its own shape; the adapters turn them
into the one form the policy engine reads. Missing device or MFA information is treated as unsafe."""
A_AWS = dict(read="GetObject", write="PutObject", download="CopyObjectOut", share="PutObjectAcl", delete="DeleteObject", configure="UpdateConfig", grant="AttachRolePolicy")
A_OS = dict(read="GET", write="PUT", download="GET?dl", share="POST?share", delete="DELETE", configure="PATCH", grant="POST?role")
A_LX = dict(read="open_r", write="open_w", download="scp_out", share="share_add", delete="unlink", configure="sudo_conf", grant="usermod")
inv = lambda d: {v: k for k, v in d.items()}


def to_native(e, env):
    if env == "public_cloud":
        return dict(eventName=A_AWS[e["action"]], eventTime=e["t"], userIdentity=dict(userName=e["user"], mfaAuthenticated=str(e["mfa"]).lower()),
                    resource=e["resource"], bytesOut=int(round(e["mb"] * 1e6)), sourceCity=e["city"], anonymisedIp=e["vpn"], failedSignIns=e["failed"], externalPrincipal=e["external"],
                    device=dict(id=e["device"], managed=e["managed"], compliant=e["patched"], encrypted=e["encrypted"]))
    if env == "private_cloud":
        return dict(method=A_OS[e["action"]], ts=e["t"], token=dict(user=e["user"], methods=["password", "totp"] if e["mfa"] else ["password"]),
                    object=e["resource"], size_kb=e["mb"] * 1000, geo=e["city"], via_vpn=e["vpn"], auth_failures=e["failed"], outbound=e["external"],
                    host=dict(name=e["device"], enrolled=e["managed"], patch_ok=e["patched"], disk_enc=e["encrypted"]))
    return ";".join(f"{k}={v}" for k, v in dict(op=A_LX[e["action"]], t=repr(e["t"]), uid=e["user"], path=e["resource"], mb=repr(e["mb"]), loc=e["city"], vpn=int(e["vpn"]),
                    pamfail=e["failed"], otp=int(e["mfa"]), ext=int(e["external"]), host=e["device"], dom=int(e["managed"]), upd=int(e["patched"]), luks=int(e["encrypted"])).items())


def from_native(n, env):
    if env == "public_cloud":
        d, i = n.get("device") or {}, n["userIdentity"]
        return dict(t=n["eventTime"], user=i["userName"], resource=n["resource"], action=inv(A_AWS)[n["eventName"]], mb=n["bytesOut"] / 1e6, device=d.get("id", "unknown"),
                    managed=d.get("managed", False), patched=d.get("compliant", False), encrypted=d.get("encrypted", False), city=n.get("sourceCity", "Unknown"),
                    vpn=n.get("anonymisedIp", True), mfa=i.get("mfaAuthenticated") == "true", failed=n.get("failedSignIns", 0), external=n.get("externalPrincipal", False))
    if env == "private_cloud":
        d, i = n.get("host") or {}, n["token"]
        return dict(t=n["ts"], user=i["user"], resource=n["object"], action=inv(A_OS)[n["method"]], mb=n["size_kb"] / 1000, device=d.get("name", "unknown"),
                    managed=d.get("enrolled", False), patched=d.get("patch_ok", False), encrypted=d.get("disk_enc", False), city=n.get("geo", "Unknown"),
                    vpn=n.get("via_vpn", True), mfa="totp" in i.get("methods", []), failed=n.get("auth_failures", 0), external=n.get("outbound", False))
    n = dict(x.split("=", 1) for x in n.split(";")); b = lambda k: n.get(k, "0") == "1"
    return dict(t=float(n["t"]), user=n["uid"], resource=n["path"], action=inv(A_LX)[n["op"]], mb=float(n["mb"]), device=n.get("host", "unknown"), managed=b("dom"), patched=b("upd"),
                encrypted=b("luks"), city=n.get("loc", "Unknown"), vpn=n.get("vpn", "1") == "1", mfa=b("otp"), failed=int(n.get("pamfail", 0)), external=b("ext"))
