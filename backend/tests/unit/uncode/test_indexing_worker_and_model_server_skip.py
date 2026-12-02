"""Regression tests for uncode-worker supervisord queues and disabled model-server/OpenSearch skips."""

from __future__ import annotations

import configparser
import importlib
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
import yaml

from onyx.db.enums import IndexModelStatus, SwitchoverType, VectorQuantization
from onyx.db.models import SearchSettings
from onyx.document_index import factory as factory_mod
from onyx.natural_language_processing import search_nlp_models as nlp_mod
from shared_configs.enums import EmbedTextType

_REPO_ROOT = Path(__file__).resolve().parents[5]
_SUPERVISORD_CONF = _REPO_ROOT / "onyx" / "backend" / "supervisord.uncode.conf"
_DOCKERFILE_UNCODE = _REPO_ROOT / "onyx" / "backend" / "Dockerfile.uncode"
_COMPOSE_UNCODE = _REPO_ROOT / "docker-compose.uncode.yml"


def _make_local_search_settings(reduced_dimension: int | None = None) -> SearchSettings:
    return SearchSettings(
        id=1,
        model_name="ibm-granite/granite-embedding-97m-multilingual-r2",
        model_dim=384,
        normalize=True,
        status=IndexModelStatus.PRESENT,
        index_name="danswer_chunk",
        switchover_type=SwitchoverType.INSTANT,
        multipass_indexing=False,
        vector_quantization=VectorQuantization.NONE,
        enable_contextual_rag=False,
        use_port_flow=False,
        provider_type=None,
        reduced_dimension=reduced_dimension,
    )


def test_supervisord_compose_and_dockerfile_cover_all_indexing_workers_and_beat() -> None:
    assert _SUPERVISORD_CONF.exists(), "onyx/backend/supervisord.uncode.conf must exist"
    raw_conf = _SUPERVISORD_CONF.read_text(encoding="utf-8")
    assert "user=root" not in raw_conf.lower()

    cp = configparser.ConfigParser()
    cp.read_string(raw_conf)

    assert cp.getboolean("supervisord", "nodaemon") is True
    assert cp.get("supervisord", "logfile") == "/var/log/onyx/supervisord.log"
    assert cp.get("supervisord", "pidfile") == "/tmp/supervisord.pid"
    assert cp.get("unix_http_server", "file") == "/tmp/supervisor.sock"
    assert cp.get("supervisorctl", "serverurl") == "unix:///tmp/supervisor.sock"

    expected_workers = {
        "program:celery_worker_primary": (
            "onyx.background.celery.apps.primary",
            "celery",
        ),
        "program:celery_worker_docfetching": (
            "onyx.background.celery.apps.docfetching",
            "connector_doc_fetching",
        ),
        "program:celery_worker_docprocessing": (
            "onyx.background.celery.apps.docprocessing",
            "docprocessing,port",
        ),
        "program:celery_worker_light": (
            "onyx.background.celery.apps.light",
            "vespa_metadata_sync",
        ),
        "program:celery_worker_heavy": (
            "onyx.background.celery.apps.heavy",
            "connector_pruning",
        ),
        "program:celery_worker_user_file_processing": (
            "onyx.background.celery.apps.user_file_processing",
            "user_file_processing",
        ),
    }

    for section, (app_mod, expected_queue) in expected_workers.items():
        assert cp.has_section(section), f"Missing {section}"
        cmd = cp.get(section, "command")
        assert app_mod in cmd
        assert f"-Q {expected_queue}" in cmd
        assert cp.get(section, "stdout_logfile").startswith("/var/log/onyx/")
        assert cp.getboolean(section, "redirect_stderr") is True
        assert cp.getboolean(section, "autorestart") is True
        assert cp.getboolean(section, "stopasgroup") is True
        assert cp.getboolean(section, "killasgroup") is True

    assert cp.has_section("program:celery_beat")
    beat_cmd = cp.get("program:celery_beat", "command")
    assert "onyx.background.celery.apps.beat beat" in beat_cmd
    assert "--schedule=/tmp/celerybeat-schedule" in beat_cmd
    assert "--pidfile=/tmp/celerybeat.pid" in beat_cmd

    assert cp.has_section("program:log-redirect-handler")
    assert cp.get("program:log-redirect-handler", "stdout_logfile") == "/dev/stdout"
    assert cp.getint("program:log-redirect-handler", "stdout_logfile_maxbytes") == 0

    dockerfile_src = _DOCKERFILE_UNCODE.read_text(encoding="utf-8")
    assert (
        "COPY --chown=onyx:onyx ./onyx/backend/supervisord.uncode.conf "
        "/etc/supervisor/conf.d/supervisord.uncode.conf"
    ) in dockerfile_src
    assert "/app/ee" not in dockerfile_src

    compose_data = yaml.safe_load(_COMPOSE_UNCODE.read_text(encoding="utf-8"))
    services = compose_data["services"]
    assert set(services.keys()) == {
        "alloydb",
        "redis",
        "uncode-api",
        "uncode-worker",
        "uncode-web",
        "lightrag-webui",
        "adminer",
    }
    worker_svc = services["uncode-worker"]
    assert worker_svc["command"] == [
        "supervisord",
        "-c",
        "/etc/supervisor/conf.d/supervisord.uncode.conf",
    ]
    assert "primary@$$HOSTNAME" in " ".join(worker_svc["healthcheck"]["test"])


def test_embedding_and_reranking_skip_disabled_model_server_when_lightrag_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_tokenizer = SimpleNamespace(encode=lambda text: list(range(len(text.split()))))
    monkeypatch.setattr(nlp_mod, "get_tokenizer", lambda **_kw: fake_tokenizer)

    post_mock = MagicMock()
    monkeypatch.setattr(nlp_mod.requests, "post", post_mock)
    monkeypatch.setattr(nlp_mod, "DISABLE_MODEL_SERVER", True)
    monkeypatch.setattr(factory_mod, "is_uncode_lightrag_index_enabled", lambda: True)

    # Default 384-dim placeholder
    embed_384 = nlp_mod.EmbeddingModel.from_db_model(
        search_settings=_make_local_search_settings(reduced_dimension=None),
        server_host="disabled",
        server_port=9001,
    )
    vecs_384 = embed_384.encode(
        texts=["first doc", "second doc"],
        text_type=EmbedTextType.PASSAGE,
    )
    assert len(vecs_384) == 2
    assert len(vecs_384[0]) == 384
    assert all(v == 0.0 for vec in vecs_384 for v in vec)
    post_mock.assert_not_called()

    # Custom reduced_dimension placeholder
    embed_768 = nlp_mod.EmbeddingModel.from_db_model(
        search_settings=_make_local_search_settings(reduced_dimension=768),
        server_host="disabled",
        server_port=9001,
    )
    vecs_768 = embed_768.encode(texts=["only one"], text_type=EmbedTextType.QUERY)
    assert len(vecs_768) == 1
    assert len(vecs_768[0]) == 768
    post_mock.assert_not_called()

    # RerankingModel returns zero scores without HTTP call
    reranker = nlp_mod.RerankingModel(
        model_name="BAAI/bge-reranker-base",
        provider_type=None,
        api_key=None,
        api_url=None,
        model_server_host="disabled",
        model_server_port=9000,
    )
    scores = reranker.predict("what is uncode?", ["passage a", "passage b", "passage c"])
    assert scores == [0.0, 0.0, 0.0]
    post_mock.assert_not_called()

    # When LightRAG mode is disabled, local model server requests are still issued
    monkeypatch.setattr(factory_mod, "is_uncode_lightrag_index_enabled", lambda: False)
    embed_resp = MagicMock()
    embed_resp.status_code = 200
    embed_resp.json.return_value = {"embeddings": [[0.25, 0.75]]}
    rerank_resp = MagicMock()
    rerank_resp.status_code = 200
    rerank_resp.json.return_value = {"scores": [0.91]}
    post_mock.side_effect = [embed_resp, rerank_resp]

    assert embed_384.encode(texts=["query"], text_type=EmbedTextType.QUERY) == [
        [0.25, 0.75]
    ]
    assert reranker.predict("q", ["p1"]) == [0.91]
    assert post_mock.call_count == 2


def test_check_for_indexing_skips_bi_encoder_warmup_when_disabled_or_lightrag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import onyx.background.celery.tasks.docprocessing.tasks as docproc_tasks

    search_settings = _make_local_search_settings()
    warmup_mock = MagicMock()
    fake_tokenizer = SimpleNamespace(encode=lambda _t: [1, 2])
    monkeypatch.setattr(nlp_mod, "warm_up_bi_encoder", warmup_mock)
    monkeypatch.setattr(nlp_mod, "get_tokenizer", lambda **_kw: fake_tokenizer)

    fake_lock = MagicMock()
    fake_lock.acquire.return_value = True
    fake_lock.owned.return_value = True
    fake_redis = MagicMock()
    fake_redis.lock.return_value = fake_lock
    fake_redis.exists.return_value = 1

    @contextmanager
    def _fake_session_ctx(*_a: Any, **_kw: Any) -> Any:
        yield MagicMock()

    monkeypatch.setattr(docproc_tasks, "get_redis_client", lambda: fake_redis)
    monkeypatch.setattr(docproc_tasks, "get_redis_replica_client", lambda: fake_redis)
    monkeypatch.setattr(
        docproc_tasks, "get_session_with_current_tenant", _fake_session_ctx
    )
    monkeypatch.setattr(
        docproc_tasks, "check_and_perform_index_swap", lambda **_kw: object()
    )
    monkeypatch.setattr(
        docproc_tasks, "get_current_search_settings", lambda _db: search_settings
    )
    monkeypatch.setattr(
        docproc_tasks,
        "fetch_indexable_standard_connector_credential_pair_ids",
        lambda *_a, **_kw: [],
    )
    monkeypatch.setattr(
        docproc_tasks, "get_secondary_search_settings", lambda _db: None
    )
    monkeypatch.setattr(
        docproc_tasks, "heal_resolved_repeated_error_states", lambda *_a, **_kw: None
    )
    monkeypatch.setattr(
        docproc_tasks,
        "_kickoff_indexing_tasks",
        lambda **_kw: docproc_tasks._KickoffResult(),
    )
    monkeypatch.setattr(
        docproc_tasks, "fail_inconsistent_index_attempts", lambda *_a, **_kw: None
    )
    monkeypatch.setattr(docproc_tasks, "get_active_index_attempts", lambda _db: [])
    monkeypatch.setattr(docproc_tasks, "MULTI_TENANT", False)

    # 1. Skipped when DISABLE_MODEL_SERVER=True & LightRAG enabled
    monkeypatch.setattr(docproc_tasks, "DISABLE_MODEL_SERVER", True)
    monkeypatch.setattr(factory_mod, "is_uncode_lightrag_index_enabled", lambda: True)
    cast(Any, docproc_tasks.check_for_indexing).run(tenant_id="public")
    warmup_mock.assert_not_called()

    # 2. Skipped when only DISABLE_MODEL_SERVER=True
    monkeypatch.setattr(factory_mod, "is_uncode_lightrag_index_enabled", lambda: False)
    cast(Any, docproc_tasks.check_for_indexing).run(tenant_id="public")
    warmup_mock.assert_not_called()

    # 3. Skipped when only LightRAG enabled
    monkeypatch.setattr(docproc_tasks, "DISABLE_MODEL_SERVER", False)
    monkeypatch.setattr(factory_mod, "is_uncode_lightrag_index_enabled", lambda: True)
    cast(Any, docproc_tasks.check_for_indexing).run(tenant_id="public")
    warmup_mock.assert_not_called()

    # 4. Runs when both are False and search settings swapped
    monkeypatch.setattr(factory_mod, "is_uncode_lightrag_index_enabled", lambda: False)
    cast(Any, docproc_tasks.check_for_indexing).run(tenant_id="public")
    warmup_mock.assert_called_once()


def test_beat_schedule_and_monitoring_skip_opensearch_when_lightrag_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import onyx.background.celery.tasks.beat_schedule as beat_schedule_mod
    import onyx.background.celery.tasks.monitoring.tasks as monitoring_tasks_mod

    refresh_mock = MagicMock()
    monkeypatch.setattr(monitoring_tasks_mod, "refresh_resource_health", refresh_mock)
    monkeypatch.setattr(factory_mod, "is_uncode_lightrag_index_enabled", lambda: True)
    cast(Any, monitoring_tasks_mod.monitor_opensearch_resources).run(
        tenant_id="public"
    )
    refresh_mock.assert_not_called()

    # Verify beat_schedule omits monitor-opensearch-resources when LightRAG is enabled
    monkeypatch.setenv("UNCODE_USE_LIGHTRAG_INDEX", "true")
    monkeypatch.setattr(factory_mod, "UNCODE_USE_LIGHTRAG_INDEX", True)
    importlib.reload(beat_schedule_mod)
    assert all(
        "monitor-opensearch-resources" not in str(t.get("name", ""))
        for t in (beat_schedule_mod.tasks_to_schedule + beat_schedule_mod.beat_cloud_tasks)
    )

    # Verify beat_schedule and monitor_opensearch_resources still run when LightRAG is disabled
    monkeypatch.setenv("UNCODE_USE_LIGHTRAG_INDEX", "false")
    monkeypatch.setattr(factory_mod, "UNCODE_USE_LIGHTRAG_INDEX", False)
    monkeypatch.setattr(factory_mod, "is_uncode_lightrag_index_enabled", lambda: False)
    try:
        importlib.reload(beat_schedule_mod)
        if not beat_schedule_mod.DISABLE_VECTOR_DB:
            assert any(
                "monitor-opensearch-resources" in str(t.get("name", ""))
                for t in (
                    beat_schedule_mod.tasks_to_schedule
                    + beat_schedule_mod.beat_cloud_tasks
                )
            )
        cast(Any, monitoring_tasks_mod.monitor_opensearch_resources).run(
            tenant_id="public"
        )
        refresh_mock.assert_called_once()
    finally:
        monkeypatch.setenv("UNCODE_USE_LIGHTRAG_INDEX", "true")
        monkeypatch.setattr(factory_mod, "UNCODE_USE_LIGHTRAG_INDEX", True)
        importlib.reload(beat_schedule_mod)


def test_should_index_recovers_initial_file_connector_after_canceled_or_interrupted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import onyx.background.celery.tasks.docprocessing.utils as docproc_utils
    from onyx.configs.constants import DocumentSource
    from onyx.connectors.models import InputType
    from onyx.db.enums import ConnectorCredentialPairStatus, IndexingStatus

    search_settings = _make_local_search_settings()
    connector = SimpleNamespace(
        id=10,
        source=DocumentSource.FILE,
        input_type=InputType.LOAD_STATE,
        refresh_freq=None,
    )

    def _make_cc_pair(status: ConnectorCredentialPairStatus) -> Any:
        return SimpleNamespace(
            id=42,
            connector_id=10,
            connector=connector,
            status=status,
            indexing_trigger=None,
            prune_after_reindex_requested_at=None,
            full_reindex_requested_at=None,
        )

    def _run_should_index(
        cc_status: ConnectorCredentialPairStatus,
        last_status: IndexingStatus,
        recent_attempts: list[Any] | None = None,
    ) -> bool:
        last_attempt = SimpleNamespace(id=101, status=last_status)
        monkeypatch.setattr(
            docproc_utils,
            "get_last_attempt_for_cc_pair",
            lambda **_kw: last_attempt,
        )
        monkeypatch.setattr(
            docproc_utils,
            "get_recent_attempts_for_cc_pair",
            lambda **_kw: recent_attempts
            if recent_attempts is not None
            else [last_attempt],
        )
        monkeypatch.setattr(
            docproc_utils, "get_resolution_times", lambda *_a, **_kw: {}
        )
        return docproc_utils.should_index(
            cc_pair=_make_cc_pair(cc_status),
            search_settings_instance=search_settings,
            secondary_index_building=False,
            db_session=MagicMock(),
        )

    # Initial File connector interrupted/canceled by worker restart should recover
    assert (
        _run_should_index(
            ConnectorCredentialPairStatus.INITIAL_INDEXING,
            IndexingStatus.CANCELED,
        )
        is True
    )
    assert (
        _run_should_index(
            ConnectorCredentialPairStatus.INITIAL_INDEXING,
            IndexingStatus.INTERRUPTED,
        )
        is True
    )

    # Completed ACTIVE File connector or FAILED INITIAL_INDEXING must NOT re-trigger
    assert (
        _run_should_index(
            ConnectorCredentialPairStatus.ACTIVE,
            IndexingStatus.SUCCESS,
        )
        is False
    )
    assert (
        _run_should_index(
            ConnectorCredentialPairStatus.INITIAL_INDEXING,
            IndexingStatus.FAILED,
        )
        is False
    )
