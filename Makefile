CONFIG ?= baseline
CONCURRENCY ?= 4
PYTHON ?= python

.PHONY: up health seed test eval load down clean release
up:
	docker compose up -d --build
health:
	docker compose exec app python -m nimbus.manage health
seed:
	docker compose exec app python -m nimbus.manage seed
test:
	docker compose run --build --rm --no-deps -e DATABASE_URL=sqlite:// -e OTEL_EXPORTER_OTLP_ENDPOINT= app python -m pytest -q
eval:
	$(PYTHON) -m nimbus.evaluate --config $(CONFIG) --restart-command "docker compose restart app"
load:
	$(PYTHON) -m nimbus.evaluate --config $(CONFIG) --load --concurrency $(CONCURRENCY)
release:
	docker compose exec app python -m nimbus.manage release $(CONFIG)
down:
	docker compose down
clean:
	docker compose down --volumes
