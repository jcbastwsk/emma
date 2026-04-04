"""
mDNS discovery — nodes find each other automatically on the LAN.

Each emma node registers itself as _emma._tcp.local. with its
hostname, port, and memory capacity. The head node collects
all registrations and builds the shard plan.
"""

import asyncio
import socket
from zeroconf import ServiceBrowser, ServiceInfo, Zeroconf

from emma.shard import NodeSpec

SERVICE_TYPE = "_emma._tcp.local."


class EmmaDiscovery:
    """Discover emma nodes on the local network."""

    def __init__(self):
        self.nodes: dict[str, NodeSpec] = {}
        self.zc = Zeroconf()

    def register(self, node: NodeSpec):
        """Register this node on the network."""
        info = ServiceInfo(
            SERVICE_TYPE,
            f"{node.name}.{SERVICE_TYPE}",
            addresses=[socket.inet_aton(socket.gethostbyname(socket.gethostname()))],
            port=node.port,
            properties={
                b"memory_gb": str(node.memory_gb).encode(),
                b"name": node.name.encode(),
            },
        )
        self.zc.register_service(info)

    def add_service(self, zc, type_, name):
        info = zc.get_service_info(type_, name)
        if info:
            host = socket.inet_ntoa(info.addresses[0])
            props = info.properties
            node = NodeSpec(
                name=props[b"name"].decode(),
                host=host,
                memory_gb=int(props[b"memory_gb"]),
                port=info.port,
            )
            self.nodes[node.name] = node

    def remove_service(self, zc, type_, name):
        pass

    def update_service(self, zc, type_, name):
        pass

    async def wait_for_nodes(self, expected: int, timeout: float = 30.0) -> list[NodeSpec]:
        """Wait until expected number of nodes are discovered."""
        browser = ServiceBrowser(self.zc, SERVICE_TYPE, self)

        for _ in range(int(timeout * 10)):
            if len(self.nodes) >= expected:
                break
            await asyncio.sleep(0.1)

        browser.cancel()
        # Sort by memory descending (biggest nodes first = most layers)
        return sorted(self.nodes.values(), key=lambda n: -n.memory_gb)

    def close(self):
        self.zc.close()
