"""The FL-M8 stale-connection bug and its fix, on a real Postgres (FL-M9 T6).

FL-M8 (docs/CLOUD_RUN_DEMO.md): the API held one psycopg connection; Neon closed it after 5 idle
minutes, and every database route returned 500 (AdminShutdown, then OperationalError) until the
instance was replaced. Here the server side of a connection is killed with pg_terminate_backend,
which is what Neon's suspend does to it:
- one plain connection fails, as in FL-M8;
- the API's pool (api.app.make_pool) notices the dead connection when it is next borrowed,
  replaces it, and the route's query succeeds.

Needs the compose Postgres (set -a; source .env; set +a; docker compose up -d --wait postgres)
and the `api` group (psycopg_pool); skipped otherwise, like the other database tests.
"""

import pytest

psycopg = pytest.importorskip("psycopg")
pytest.importorskip("psycopg_pool")


def conninfo() -> str:
    from filinglens.serve.cost_meter import pg_conninfo

    try:
        info = pg_conninfo()
        with psycopg.connect(info, connect_timeout=3):
            pass
    except (SystemExit, psycopg.OperationalError) as error:
        pytest.skip(f"Postgres not reachable: {error}")
    return info


def terminate(info: str, pid: int) -> None:
    with psycopg.connect(info, autocommit=True) as admin:
        assert admin.execute("SELECT pg_terminate_backend(%s)", (pid,)).fetchone()[0]


def backend_pid(store) -> int:
    return store._all("SELECT pg_backend_pid()")[0][0]


def test_a_single_connection_dies_with_its_server_side():
    info = conninfo()
    con = psycopg.connect(info, autocommit=True)
    terminate(info, con.execute("SELECT pg_backend_pid()").fetchone()[0])
    with pytest.raises(psycopg.OperationalError):  # FL-M8's failure, reproduced
        con.execute("SELECT 1")
    con.close()


def test_the_pool_replaces_a_connection_the_server_closed():
    from filinglens.api.app import PgStore, make_pool
    from filinglens.api.hardening import Settings

    info = conninfo()
    pool = make_pool(Settings(), conninfo=info)
    pool.open(wait=True, timeout=10)
    try:
        store = PgStore(pool)
        first = backend_pid(store)
        terminate(info, first)  # the idle pooled connection is now dead on the server
        assert store.ping() is True  # the route's query still works
        assert backend_pid(store) != first  # on a fresh connection
        assert pool.get_stats().get("connections_lost", 0) >= 1
    finally:
        pool.close()


def test_new_pool_connections_are_prepared_like_demo_db_connect():
    from filinglens.api.app import PgStore, make_pool
    from filinglens.api.hardening import Settings

    pool = make_pool(Settings(), conninfo=conninfo())
    pool.open(wait=True, timeout=10)
    try:
        assert PgStore(pool)._all("SHOW plan_cache_mode")[0][0] == "force_custom_plan"
    finally:
        pool.close()
