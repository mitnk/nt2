.PHONY: build test test-model lint fmt serve chat bench

build:
	cargo build --release

test:
	cargo test --release

# Needs the weights in ~/models/neutrino-2 or $$NT2_MODEL.
test-model:
	cargo test --release --test model -- --ignored --test-threads=1

lint:
	cargo fmt --check
	cargo clippy --release --all-targets -- -D warnings

fmt:
	cargo fmt

serve chat bench: build
	./target/release/nt2 $@

install: build
	cp ./target/release/nt2 /usr/local/bin/nt2.new && mv /usr/local/bin/nt2.new /usr/local/bin/nt2

