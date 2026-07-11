//! Project automation entry point.

mod phase8_benchmark;

fn main() -> anyhow::Result<()> {
    phase8_benchmark::main(std::env::args().skip(1))
}
