"""The servers that a generated project can need next to it, such as Redis."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Service:
    """One server, and how to see that a project uses it."""

    name: str
    label: str
    imports: frozenset[str]
    """A project that imports one of these needs the server."""
    schemes: tuple[str, ...] = ()
    """A setting whose default starts with one of these holds its address."""
    port: int = 0
    image: str = ""
    """The official image. The project check takes the server from it, and the README names it."""


REDIS = Service(
    "redis",
    "Redis",
    frozenset({"redis", "aioredis", "redis_om", "aredis_om", "arq", "rq"}),
    ("redis://", "rediss://"),
    port=6379,
    image="redis:7.2",
)

# Only one with an image is there during the project check.
SERVICES = (
    REDIS,
    Service(
        "postgres",
        "PostgreSQL",
        frozenset({"psycopg", "psycopg2", "asyncpg"}),
        ("postgres://", "postgresql:", "postgresql+"),
    ),
    Service("mysql", "MySQL", frozenset({"pymysql", "aiomysql", "MySQLdb"}), ("mysql:", "mysql+")),
    Service("mongodb", "MongoDB", frozenset({"pymongo", "motor", "beanie"}), ("mongodb",)),
    Service("rabbitmq", "RabbitMQ", frozenset({"pika", "aio_pika"}), ("amqp://", "amqps://")),
    Service("kafka", "Kafka", frozenset({"kafka", "aiokafka", "confluent_kafka"})),
    Service("memcached", "Memcached", frozenset({"pymemcache", "aiomcache"})),
)


def start_command(service: Service) -> str:
    """Return the command that starts *service* on a developer's computer, or ""."""
    if not service.image:
        return ""
    # Without an address, Docker opens the port to the whole local network, with no password.
    return f"docker run -d -p 127.0.0.1:{service.port}:{service.port} {service.image}"
