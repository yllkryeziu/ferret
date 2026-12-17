use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = ferret_cli::run_ferret_rg(&args);
    ExitCode::from(code as u8)
}
