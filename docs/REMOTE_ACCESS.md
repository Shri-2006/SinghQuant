# Reaching the dashboard remotely (policy P-9)

The Streamlit dashboard has no login. It shows every strategy's positions,
cash, orders and P&L. `docker-compose.yml` therefore publishes it on the
host's **loopback interface only**:

```yaml
ports:
  - "127.0.0.1:8501:8501"
```

Inside the container Streamlit still listens on `0.0.0.0:8501`. That is
required: Docker forwards the published port to the container's own network
interface, and the container's healthcheck calls `127.0.0.1:8501` from inside
the container. Do not change either side.

You reach the dashboard through an encrypted channel that ends on the host:
an SSH tunnel, or Tailscale. **Never** do any of the following:

- add a firewall, router port-forward, cloud security-list or NSG rule for 8501;
- change the mapping back to `8501:8501` or `0.0.0.0:8501:8501`;
- use `tailscale funnel`, which publishes to the public internet.

Docker writes its own iptables rules ahead of `ufw` and most host firewalls.
A port published on all interfaces is reachable even when the host firewall
"denies" it. The loopback binding is what keeps the dashboard private.

## Check the binding (any host)

Run this after `docker compose up -d` (and only once §10 step 6 of
`FOURTH_PASS_VALIDATION.md` has been approved):

```bash
docker compose port dashboard 8501
```

Expected: `127.0.0.1:8501`.

```bash
ss -ltn | grep ':8501 '
```

Expected: a single `127.0.0.1:8501` listener, with no `0.0.0.0:8501` and no
`[::]:8501`.

From **another** machine, the dashboard must not answer on the host's address:

```bash
curl -m 5 -sS http://HOST_ADDRESS:8501/_stcore/health
```

Expected: connection refused or a timeout, never `ok`.

## SSH tunnel (Acer V7, Azure, Oracle and any Linux host)

On your own computer:

```bash
ssh -N -L 8501:127.0.0.1:8501 USER@HOST
```

Then open <http://localhost:8501>. Stop the tunnel with Ctrl-C. If 8501 is
already in use on your computer, pick another local port:

```bash
ssh -N -L 18501:127.0.0.1:8501 USER@HOST
```

Then open <http://localhost:18501>.

To make it permanent, add this to `~/.ssh/config` on your computer and run
`ssh -N singhquant`:

```
Host singhquant
    HostName HOST
    User USER
    LocalForward 8501 127.0.0.1:8501
    ExitOnForwardFailure yes
    ServerAliveInterval 30
```

On Windows, the built-in OpenSSH client takes the same `ssh -N -L ...`
command. In PuTTY, go to Connection → SSH → Tunnels and set Source port
`8501` and Destination `127.0.0.1:8501`.

Check the tunnel from your computer:

```bash
curl -s http://localhost:8501/_stcore/health
```

Expected: `ok`.

## Tailscale

Use Tailscale on its own to reach the host, or with `tailscale serve`.

**SSH over the tailnet (recommended).** This is the same tunnel, addressed to
the machine's Tailscale name or 100.x address, so SSH does not need to be
reachable from the internet at all:

```bash
ssh -N -L 8501:127.0.0.1:8501 USER@MACHINE-NAME
```

**`tailscale serve`.** This proxies tailnet-only HTTPS to the loopback port,
for opening the dashboard from a phone without an SSH client:

```bash
sudo tailscale serve --bg 8501
```

```bash
tailscale serve status
```

```bash
sudo tailscale serve reset
```

These commands use the syntax of Tailscale 1.52 and later. Older versions use
a different syntax, so check `tailscale serve --help` on the host first. The
first command starts serving, the second shows what is served, and the third
stops it. Restrict who can reach the machine with your tailnet's access
controls (only your own devices). `tailscale serve` is tailnet-only;
`tailscale funnel` is public and must not be used.

Do not bind the compose port to the host's Tailscale address (for example
`100.x.y.z:8501:8501`). The container would fail to start whenever
`tailscaled` is not up yet, and the address differs on every host.

## Host notes

### Acer V7 (home network)

- Do not add a router port-forward for 8501. Do not add a `ufw` rule for it;
  none is needed.
- Use the SSH tunnel from your laptop on the home network, or Tailscale from
  anywhere.
- The bots and the dashboard both run here. A second host must never run
  `trading_bots` against the same Alpaca account or the same database.

### Azure virtual machine

- The network security group has **no** inbound rule for 8501. Allow SSH (22)
  only from your own address, or not at all if you use Tailscale or Azure
  Bastion.
- With Azure Bastion (Standard SKU, native client support enabled), open an
  SSH tunnel through Bastion first, then forward the dashboard over it:

```bash
az network bastion tunnel --name BASTION_NAME --resource-group RESOURCE_GROUP --target-resource-id VM_RESOURCE_ID --resource-port 22 --port 2222
```

```bash
ssh -p 2222 -N -L 8501:127.0.0.1:8501 USER@127.0.0.1
```

### Oracle Cloud (future deployment)

- The security list and any network security group have **no** ingress rule
  for 8501. Allow SSH only from your own address, or use Tailscale.
- Use the same SSH tunnel or Tailscale steps as above.
- Keep account identifiers, tenancy and subnet OCIDs, and Tailscale addresses
  out of the repository (`ENGINEERING_AUDIT.md`, security notes).

## If the dashboard does not open through the tunnel

1. On the host, check the dashboard itself:

   ```bash
   docker compose ps dashboard
   ```

   Expected: `Up (healthy)`.

   ```bash
   curl -s http://127.0.0.1:8501/_stcore/health
   ```

   Expected: `ok`.

2. If the host answers but the tunnel does not, the SSH side is at fault.
   Check `ExitOnForwardFailure`, and whether the local port is already in use.

3. Never "fix" it by publishing the port on another interface.
