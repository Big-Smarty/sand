//! Reproducible Phase 8 release benchmark and report comparison.

use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    num::NonZeroU32,
    path::{Path, PathBuf},
    process::Command,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail, ensure};
use sand_engine::{
    EditBatch, GpuStageTiming, SimulationConfig, SimulationSchedule, SimulationStage, Telemetry,
    gpu::{GpuContext, GpuContextConfig, GpuSimulation},
    persistence::{Snapshot, encode},
};
use sand_shared::{
    AIR_SCALE, AirCell, Cell, DebugCounters, MaterialId, ThermalDiagnostics, counter_hash,
    default_cell_for_material_id, encode_fan_aux,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use vulkano::device::physical::DriverId;

const FIXTURE_NAME: &str = "phase8_release_v1";
const SCHEMA_VERSION: u32 = 1;
const WIDTH: u32 = 1_920;
const HEIGHT: u32 = 1_080;
const AIR_WIDTH: u32 = WIDTH.div_ceil(AIR_SCALE);
const AIR_HEIGHT: u32 = HEIGHT.div_ceil(AIR_SCALE);
const CELL_COUNT: u32 = WIDTH * HEIGHT;
const AIR_COUNT: u32 = AIR_WIDTH * AIR_HEIGHT;
const SEED: u32 = 0x5eed_0008;
const DEFAULT_TRIALS: u32 = 3;
const DEFAULT_WARMUP: u32 = 64;
const DEFAULT_SAMPLES: u32 = 200;
const SMOKE_TRIALS: u32 = 1;
const SMOKE_WARMUP: u32 = 8;
const SMOKE_SAMPLES: u32 = 16;
const WALL_GATE_NS: u64 = 100_000_000;
const TARGET_VENDOR_ID: u32 = 0x1002;
const TARGET_DEVICE_ID: u32 = 0x1900;
const SHADER_PATH: &str = "assets/shaders/generated/sand_shaders.spv";
const SHADER_LOCK_PATH: &str = "assets/shaders/generated/SHADERS.lock";

const USAGE: &str = "\
Usage:
  cargo run --release -p xtask -- phase8-benchmark --schedule dense|activity [OPTIONS]
  cargo run --release -p xtask -- phase8-benchmark --validation-smoke [OPTIONS]
  cargo run --release -p xtask -- phase8-compare [OPTIONS]

Benchmark options:
  --fixture NAME          Fixture contract (must be phase8_release_v1)
  --schedule MODE         dense or activity
  --validation-smoke      Activity, validation on, 1 trial, 8 warmup, 16 samples
  --validation            Enable Vulkan validation (non-verdict runs only)
  --unofficial            Permit non-gating arguments or hardware
  --trials N              Trial count (official default: 3)
  --warmup N              Warmup ticks after each restore (official default: 64)
  --samples N             Contiguous measured ticks (official default: 200)
  --output PATH           JSON report path

Comparison options:
  --dense PATH            Dense report path
  --activity PATH         Activity report path
  --output PATH           Comparison JSON path
";

const SCENES: [Scene; 5] = [
    Scene::EmptyStill,
    Scene::AirCheckerboard,
    Scene::Localized625,
    Scene::Distributed625,
    Scene::Dense75,
];

// These are filled from the exact V2 encoding and deliberately make any
// fixture drift a reviewed benchmark-contract change.
const FROZEN_FIXTURE_HASHES: [(Scene, &str); 5] = [
    (
        Scene::EmptyStill,
        "262657a29144d2caff719e03a1d3b9cb81c1f8d8ab4a386f7cac2a2218c41e20",
    ),
    (
        Scene::AirCheckerboard,
        "34ca7db0b9d050f10919cb24e84703b219a1a64f6f9c019785e937dfebe68dd8",
    ),
    (
        Scene::Localized625,
        "e01fed31afe8f21fc99a8e33a5f03effc7582f527eef5dd5396fbfad514fd666",
    ),
    (
        Scene::Distributed625,
        "b5cfbc295b7aa14c513b2444d46ee6142040a7bc1dfbd9fc978077855ed2d42e",
    ),
    (
        Scene::Dense75,
        "965746ba8bfa9f42701c02a839a84d38e6805344fa721d7a1b2b86d5a3d5e3d7",
    ),
];

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Scene {
    EmptyStill,
    AirCheckerboard,
    Localized625,
    Distributed625,
    Dense75,
}

impl Scene {
    const fn name(self) -> &'static str {
        match self {
            Self::EmptyStill => "empty_still",
            Self::AirCheckerboard => "air_checkerboard",
            Self::Localized625 => "localized_6_25",
            Self::Distributed625 => "distributed_6_25",
            Self::Dense75 => "dense_75",
        }
    }

    const fn expected_occupied(self) -> u32 {
        match self {
            Self::EmptyStill | Self::AirCheckerboard => 0,
            Self::Localized625 | Self::Distributed625 => 129_600,
            Self::Dense75 => 1_555_200,
        }
    }

    const fn occupied(self, x: u32, y: u32) -> bool {
        match self {
            Self::EmptyStill | Self::AirCheckerboard => false,
            Self::Localized625 => (x >= 720 && x < 1_200) && (y >= 405 && y < 675),
            Self::Distributed625 => x.is_multiple_of(4) && y.is_multiple_of(4),
            Self::Dense75 => !(x + y).is_multiple_of(4),
        }
    }

    fn frozen_hash(self) -> &'static str {
        FROZEN_FIXTURE_HASHES
            .iter()
            .find_map(|&(scene, hash)| (scene == self).then_some(hash))
            .expect("every required scene has a frozen hash")
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
enum ScheduleName {
    Dense,
    Activity,
}

impl ScheduleName {
    const fn as_engine(self) -> SimulationSchedule {
        match self {
            Self::Dense => SimulationSchedule::Dense,
            Self::Activity => SimulationSchedule::Activity,
        }
    }

    const fn report_filename(self) -> &'static str {
        match self {
            Self::Dense => "phase8-dense.json",
            Self::Activity => "phase8-activity.json",
        }
    }
}

impl TryFrom<&str> for ScheduleName {
    type Error = anyhow::Error;

    fn try_from(value: &str) -> Result<Self> {
        match value {
            "dense" => Ok(Self::Dense),
            "activity" => Ok(Self::Activity),
            _ => bail!("invalid schedule {value:?}; expected dense or activity"),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct BenchmarkArgs {
    fixture: String,
    schedule: ScheduleName,
    validation_smoke: bool,
    validation: bool,
    unofficial: bool,
    trials: u32,
    warmup: u32,
    samples: u32,
    output: PathBuf,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct CompareArgs {
    dense: PathBuf,
    activity: PathBuf,
    output: PathBuf,
}

enum ParsedCommand {
    Benchmark(BenchmarkArgs),
    Compare(CompareArgs),
    Help,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct BenchmarkReport {
    schema_version: u32,
    fixture: String,
    official_evidence: bool,
    git: GitMetadata,
    shader: ShaderMetadata,
    arguments: ArgumentsReport,
    device: DeviceReport,
    environment_pre: EnvironmentSnapshot,
    environment_post: EnvironmentSnapshot,
    scenes: Vec<SceneReport>,
    verdict: BenchmarkVerdict,
    warnings: Vec<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct GitMetadata {
    commit: String,
    dirty: bool,
    porcelain: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct ShaderMetadata {
    path: String,
    sha256: String,
    lock_sha256: Option<String>,
    lock_matches: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct ArgumentsReport {
    schedule: ScheduleName,
    validation: bool,
    validation_smoke: bool,
    trials: u32,
    warmup_ticks: u32,
    samples_per_trial: u32,
    flight_frames: u32,
    width: u32,
    height: u32,
    air_width: u32,
    air_height: u32,
    seed: u32,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct DeviceReport {
    vendor_id: u32,
    device_id: u32,
    device_name: String,
    device_type: String,
    driver_id: Option<String>,
    driver_name: Option<String>,
    driver_info: Option<String>,
    driver_version: u32,
    api_version: String,
    device_uuid: Option<String>,
    queue_family_index: u32,
    queue_flags: String,
    timestamp_valid_bits: Option<u32>,
    timestamp_period_ns: f32,
    timestamp_compute_and_graphics: bool,
    max_compute_work_group_count: [u32; 3],
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct EnvironmentSnapshot {
    kernel: Option<String>,
    rustc_verbose: Option<String>,
    cpu_model: Option<String>,
    cpu_governors: Vec<String>,
    ac_online: BTreeMap<String, String>,
    gpu_sysfs: BTreeMap<String, String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct SceneReport {
    name: String,
    initial_occupied_cells: u32,
    fixture_hash: String,
    trials: Vec<TrialReport>,
    worst_trial_wall_p95_ns: u64,
    final_state_hash: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct TrialReport {
    trial_index: u32,
    samples: Vec<SampleReport>,
    submit_ns: Percentiles,
    wall_ns: Percentiles,
    gpu_tick_ns: Option<Percentiles>,
    scheduled_tiles: Option<Percentiles>,
    stage_gpu_ns: Vec<StagePercentiles>,
    final_diagnostics: FinalDiagnostics,
    final_state_hash: String,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
struct FinalDiagnostics {
    material_counts: [u32; 14],
    invalid_material_count: u32,
    repaired_or_clamped: u32,
    phase_transitions: u32,
    ignitions: u32,
    extinguishments: u32,
    burnouts: u32,
    burning_cells: u32,
    hot_cells: u32,
    cold_cells: u32,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct SampleReport {
    sample_index: u32,
    completed_tick: u32,
    submit_ns: u64,
    wall_ns: u64,
    gpu_tick_ticks: Option<u64>,
    gpu_tick_ns: Option<u64>,
    occupied_cell_count: u32,
    scheduled_tile_count: Option<u32>,
    total_tile_count: u32,
    stages: Vec<StageSample>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct StageSample {
    stage: String,
    duration_ticks: u64,
    nanoseconds: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct StagePercentiles {
    stage: String,
    nanoseconds: Percentiles,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
struct Percentiles {
    p50: u64,
    p95: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct BenchmarkVerdict {
    applicable: bool,
    wall_p95_limit_ns: u64,
    all_scenes_under_limit: bool,
    passed: Option<bool>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct ComparisonReport {
    schema_version: u32,
    fixture: String,
    dense_report: String,
    activity_report: String,
    official_inputs: bool,
    scenes: Vec<ComparisonScene>,
    hashes_match: bool,
    diagnostics_match: bool,
    empty_and_localized_improve_at_least_10_percent: bool,
    no_scene_regresses_more_than_5_percent: bool,
    activity_meets_100_ms_gate: bool,
    measured_promotion_rule_passed: bool,
    promote_activity_default: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct ComparisonScene {
    name: String,
    dense_worst_wall_p95_ns: u64,
    activity_worst_wall_p95_ns: u64,
    improvement_basis_points: i64,
    fixture_hash_matches: bool,
    final_state_hash_matches: bool,
    final_diagnostics_match: bool,
}

pub(crate) fn main(arguments: impl IntoIterator<Item = String>) -> Result<()> {
    match parse_command(arguments)? {
        ParsedCommand::Benchmark(arguments) => run_benchmark(arguments),
        ParsedCommand::Compare(arguments) => run_comparison(arguments),
        ParsedCommand::Help => {
            print!("{USAGE}");
            Ok(())
        }
    }
}

fn parse_command(arguments: impl IntoIterator<Item = String>) -> Result<ParsedCommand> {
    let mut arguments = arguments.into_iter();
    let Some(command) = arguments.next() else {
        return Ok(ParsedCommand::Help);
    };
    let rest = arguments.collect::<Vec<_>>();
    match command.as_str() {
        "phase8-benchmark" => parse_benchmark_args(&rest).map(ParsedCommand::Benchmark),
        "phase8-compare" => parse_compare_args(&rest).map(ParsedCommand::Compare),
        "-h" | "--help" | "help" => Ok(ParsedCommand::Help),
        _ => bail!("unknown xtask command {command:?}\n\n{USAGE}"),
    }
}

fn parse_benchmark_args(arguments: &[String]) -> Result<BenchmarkArgs> {
    let mut fixture = FIXTURE_NAME.to_owned();
    let mut schedule = None;
    let mut validation_smoke = false;
    let mut validation = false;
    let mut unofficial = false;
    let mut trials = None;
    let mut warmup = None;
    let mut samples = None;
    let mut output = None;
    let mut index = 0;
    while index < arguments.len() {
        match arguments[index].as_str() {
            "--fixture" => fixture = option_value(arguments, &mut index, "--fixture")?,
            "--schedule" => {
                let value = option_value(arguments, &mut index, "--schedule")?;
                schedule = Some(ScheduleName::try_from(value.as_str())?);
            }
            "--validation-smoke" => validation_smoke = true,
            "--validation" => validation = true,
            "--unofficial" => unofficial = true,
            "--trials" => {
                trials = Some(parse_positive(
                    &option_value(arguments, &mut index, "--trials")?,
                    "--trials",
                )?);
            }
            "--warmup" => {
                warmup = Some(parse_positive(
                    &option_value(arguments, &mut index, "--warmup")?,
                    "--warmup",
                )?);
            }
            "--samples" => {
                samples = Some(parse_positive(
                    &option_value(arguments, &mut index, "--samples")?,
                    "--samples",
                )?);
            }
            "--output" => {
                output = Some(PathBuf::from(option_value(
                    arguments, &mut index, "--output",
                )?));
            }
            "-h" | "--help" => bail!("{USAGE}"),
            unknown => bail!("unknown phase8-benchmark option {unknown:?}"),
        }
        index += 1;
    }

    ensure!(
        fixture == FIXTURE_NAME,
        "unsupported fixture {fixture:?}; official evidence requires {FIXTURE_NAME}"
    );
    let (schedule, validation, trials, warmup, samples, default_output) = if validation_smoke {
        ensure!(
            schedule.is_none() || schedule == Some(ScheduleName::Activity),
            "validation smoke always uses Activity"
        );
        ensure!(
            trials.unwrap_or(SMOKE_TRIALS) == SMOKE_TRIALS
                && warmup.unwrap_or(SMOKE_WARMUP) == SMOKE_WARMUP
                && samples.unwrap_or(SMOKE_SAMPLES) == SMOKE_SAMPLES,
            "validation smoke is frozen at 1 trial, 8 warmup ticks, and 16 samples"
        );
        (
            ScheduleName::Activity,
            true,
            SMOKE_TRIALS,
            SMOKE_WARMUP,
            SMOKE_SAMPLES,
            "phase8-validation.json",
        )
    } else {
        let schedule = schedule.context("--schedule dense|activity is required")?;
        (
            schedule,
            validation,
            trials.unwrap_or(DEFAULT_TRIALS),
            warmup.unwrap_or(DEFAULT_WARMUP),
            samples.unwrap_or(DEFAULT_SAMPLES),
            schedule.report_filename(),
        )
    };
    ensure!(
        trials > 0 && warmup > 0 && samples > 0,
        "counts must be nonzero"
    );
    if !unofficial && !validation_smoke {
        ensure!(
            !validation,
            "official performance evidence refuses validation-enabled runs"
        );
        ensure!(
            trials == DEFAULT_TRIALS && warmup == DEFAULT_WARMUP && samples == DEFAULT_SAMPLES,
            "official performance evidence requires 3 trials, 64 warmup ticks, and 200 samples"
        );
    }

    Ok(BenchmarkArgs {
        fixture,
        schedule,
        validation_smoke,
        validation,
        unofficial,
        trials,
        warmup,
        samples,
        output: output.unwrap_or_else(|| {
            workspace_root()
                .join("target/benchmarks")
                .join(default_output)
        }),
    })
}

fn parse_compare_args(arguments: &[String]) -> Result<CompareArgs> {
    let mut dense = workspace_root().join("target/benchmarks/phase8-dense.json");
    let mut activity = workspace_root().join("target/benchmarks/phase8-activity.json");
    let mut output = workspace_root().join("target/benchmarks/phase8-comparison.json");
    let mut index = 0;
    while index < arguments.len() {
        match arguments[index].as_str() {
            "--dense" => dense = PathBuf::from(option_value(arguments, &mut index, "--dense")?),
            "--activity" => {
                activity = PathBuf::from(option_value(arguments, &mut index, "--activity")?)
            }
            "--output" => output = PathBuf::from(option_value(arguments, &mut index, "--output")?),
            "-h" | "--help" => bail!("{USAGE}"),
            unknown => bail!("unknown phase8-compare option {unknown:?}"),
        }
        index += 1;
    }
    Ok(CompareArgs {
        dense,
        activity,
        output,
    })
}

fn option_value(arguments: &[String], index: &mut usize, option: &str) -> Result<String> {
    *index += 1;
    arguments
        .get(*index)
        .cloned()
        .with_context(|| format!("{option} requires a value"))
}

fn parse_positive(value: &str, option: &str) -> Result<u32> {
    let value = value
        .parse::<u32>()
        .with_context(|| format!("{option} requires a positive integer"))?;
    ensure!(value > 0, "{option} must be nonzero");
    Ok(value)
}

fn run_benchmark(arguments: BenchmarkArgs) -> Result<()> {
    ensure!(
        !cfg!(debug_assertions),
        "Phase 8 benchmarks require cargo run --release -p xtask"
    );
    let root = workspace_root();
    let git = git_metadata(&root)?;
    let shader = shader_metadata(&root)?;
    let official_evidence = !arguments.unofficial && !arguments.validation_smoke;
    if official_evidence {
        ensure!(
            !git.dirty,
            "refusing official evidence from a dirty worktree:\n{}",
            git.porcelain
        );
        ensure!(
            shader.lock_matches,
            "refusing official evidence because generated SPIR-V does not match SHADERS.lock"
        );
    }

    let context = GpuContext::headless(GpuContextConfig {
        validation: arguments.validation,
        frames_in_flight: NonZeroU32::MIN,
    })
    .context("create the Phase 8 headless Vulkan context")?;
    let device = device_report(&context);
    if official_evidence {
        validate_official_device(&context, &device)?;
    }

    let mut warnings = vec![
        "External GPU/CPU load and desktop compositing are not isolated; review the recorded pre/post evidence before accepting a verdict.".to_owned(),
        "The runner records power and clock policy best-effort and never changes system settings.".to_owned(),
    ];
    let environment_pre = environment_snapshot(&root, &device, &mut warnings);

    let mut simulation = GpuSimulation::new_with_schedule(
        &context,
        SimulationConfig {
            width: WIDTH,
            height: HEIGHT,
            seed: SEED,
        },
        arguments.schedule.as_engine(),
    )
    .context("construct the Phase 8 simulation")?;
    let mut scenes = Vec::with_capacity(SCENES.len());
    for scene in SCENES {
        eprintln!(
            "phase8: running {} ({:?})",
            scene.name(),
            arguments.schedule
        );
        scenes.push(run_scene(&mut simulation, &arguments, scene)?);
    }

    let environment_post = environment_snapshot(&root, &device, &mut warnings);
    warnings.sort();
    warnings.dedup();
    for warning in &warnings {
        eprintln!("warning: {warning}");
    }
    let all_scenes_under_limit = scenes
        .iter()
        .all(|scene| scene.worst_trial_wall_p95_ns <= WALL_GATE_NS);
    let verdict_applicable = official_evidence && arguments.schedule == ScheduleName::Activity;
    let report = BenchmarkReport {
        schema_version: SCHEMA_VERSION,
        fixture: arguments.fixture.clone(),
        official_evidence,
        git,
        shader,
        arguments: ArgumentsReport {
            schedule: arguments.schedule,
            validation: arguments.validation,
            validation_smoke: arguments.validation_smoke,
            trials: arguments.trials,
            warmup_ticks: arguments.warmup,
            samples_per_trial: arguments.samples,
            flight_frames: 1,
            width: WIDTH,
            height: HEIGHT,
            air_width: AIR_WIDTH,
            air_height: AIR_HEIGHT,
            seed: SEED,
        },
        device,
        environment_pre,
        environment_post,
        scenes,
        verdict: BenchmarkVerdict {
            applicable: verdict_applicable,
            wall_p95_limit_ns: WALL_GATE_NS,
            all_scenes_under_limit,
            passed: verdict_applicable.then_some(all_scenes_under_limit),
        },
        warnings,
    };
    write_json(&arguments.output, &report)?;
    eprintln!("phase8: wrote {}", arguments.output.display());
    if verdict_applicable {
        ensure!(
            all_scenes_under_limit,
            "activity benchmark exceeded the 100 ms wall-p95 gate; report was preserved"
        );
    }
    Ok(())
}

fn run_scene(
    simulation: &mut GpuSimulation,
    arguments: &BenchmarkArgs,
    scene: Scene,
) -> Result<SceneReport> {
    let fixture = build_fixture(scene)?;
    let fixture_hash = hash_snapshot(&fixture)?;
    ensure!(
        fixture_hash == scene.frozen_hash(),
        "{} fixture hash drift: expected {}, found {}",
        scene.name(),
        scene.frozen_hash(),
        fixture_hash
    );
    let initial_occupied_cells = fixture
        .cells()
        .iter()
        .filter(|cell| cell.material_id != MaterialId::Empty as u32)
        .count() as u32;
    ensure!(
        initial_occupied_cells == scene.expected_occupied(),
        "{} occupancy drift: expected {}, found {}",
        scene.name(),
        scene.expected_occupied(),
        initial_occupied_cells
    );

    let mut trials = Vec::with_capacity(arguments.trials as usize);
    let edits = EditBatch::default();
    for trial_index in 0..arguments.trials {
        simulation
            .restore_snapshot(&fixture)
            .with_context(|| format!("restore {} trial {trial_index}", scene.name()))?;
        simulation
            .set_schedule(arguments.schedule.as_engine())
            .context("select benchmark schedule after restore")?;
        for _ in 0..arguments.warmup {
            simulation
                .step(&edits)
                .with_context(|| format!("warm up {} trial {trial_index}", scene.name()))?;
        }
        simulation
            .wait_for_tick_completion()
            .context("wait after warmup")?;

        let mut samples = Vec::with_capacity(arguments.samples as usize);
        for sample_index in 0..arguments.samples {
            let wall_start = Instant::now();
            simulation
                .step(&edits)
                .with_context(|| format!("submit {} sample {sample_index}", scene.name()))?;
            let submit_ns = duration_ns(wall_start.elapsed())?;
            simulation
                .wait_for_tick_completion()
                .with_context(|| format!("wait {} sample {sample_index}", scene.name()))?;
            let wall_ns = duration_ns(wall_start.elapsed())?;
            let telemetry = simulation
                .telemetry()
                .with_context(|| format!("read {} sample {sample_index} telemetry", scene.name()))?
                .context("a successful full tick must publish telemetry")?;
            validate_sample_telemetry(arguments, simulation, &telemetry)?;
            samples.push(sample_report(sample_index, submit_ns, wall_ns, telemetry));
        }
        let final_diagnostics = final_diagnostics(
            simulation
                .debug_counters()
                .with_context(|| format!("read {} material counters", scene.name()))?,
            simulation
                .thermal_diagnostics()
                .with_context(|| format!("read {} thermal diagnostics", scene.name()))?,
        );
        let final_state_hash = hash_snapshot(
            &simulation
                .snapshot()
                .with_context(|| format!("snapshot {} trial {trial_index}", scene.name()))?,
        )?;
        trials.push(trial_report(
            trial_index,
            samples,
            final_diagnostics,
            final_state_hash,
        )?);
    }

    let final_hashes = trials
        .iter()
        .map(|trial| trial.final_state_hash.as_str())
        .collect::<BTreeSet<_>>();
    ensure!(
        final_hashes.len() == 1,
        "{} final state hashes differ between trials: {final_hashes:?}",
        scene.name()
    );
    ensure!(
        trials
            .windows(2)
            .all(|pair| pair[0].final_diagnostics == pair[1].final_diagnostics),
        "{} final diagnostics differ between trials",
        scene.name()
    );
    let final_state_hash = final_hashes
        .first()
        .expect("at least one validated trial")
        .to_string();
    let worst_trial_wall_p95_ns = trials
        .iter()
        .map(|trial| trial.wall_ns.p95)
        .max()
        .expect("at least one validated trial");
    Ok(SceneReport {
        name: scene.name().to_owned(),
        initial_occupied_cells,
        fixture_hash,
        trials,
        worst_trial_wall_p95_ns,
        final_state_hash,
    })
}

fn validate_sample_telemetry(
    arguments: &BenchmarkArgs,
    simulation: &GpuSimulation,
    telemetry: &Telemetry,
) -> Result<()> {
    ensure!(
        telemetry.effective_schedule == arguments.schedule.as_engine(),
        "measured tick used {:?}, expected {:?}",
        telemetry.effective_schedule,
        arguments.schedule.as_engine()
    );
    ensure!(
        telemetry.sample_tick == simulation.tick_count(),
        "telemetry tick {} does not match simulation tick {}",
        telemetry.sample_tick,
        simulation.tick_count()
    );
    ensure!(
        telemetry.total_tile_count == 8_160,
        "benchmark tile count drifted to {}",
        telemetry.total_tile_count
    );
    match arguments.schedule {
        ScheduleName::Dense => ensure!(
            telemetry.scheduled_tile_count.is_none(),
            "Dense telemetry must not publish scheduled tiles"
        ),
        ScheduleName::Activity => ensure!(
            telemetry.scheduled_tile_count.is_some(),
            "Activity telemetry must publish scheduled tiles"
        ),
    }
    if !arguments.validation_smoke && !arguments.unofficial {
        ensure!(
            telemetry.gpu_tick_ticks.is_some() && telemetry.gpu_tick_ns.is_some(),
            "official evidence requires GPU timestamps"
        );
    }
    Ok(())
}

fn sample_report(
    sample_index: u32,
    submit_ns: u64,
    wall_ns: u64,
    telemetry: Telemetry,
) -> SampleReport {
    SampleReport {
        sample_index,
        completed_tick: telemetry.sample_tick,
        submit_ns,
        wall_ns,
        gpu_tick_ticks: telemetry.gpu_tick_ticks,
        gpu_tick_ns: telemetry.gpu_tick_ns,
        occupied_cell_count: telemetry.occupied_cell_count,
        scheduled_tile_count: telemetry.scheduled_tile_count,
        total_tile_count: telemetry.total_tile_count,
        stages: telemetry.stages.into_iter().map(stage_sample).collect(),
    }
}

fn stage_sample(timing: GpuStageTiming) -> StageSample {
    StageSample {
        stage: stage_name(timing.stage).to_owned(),
        duration_ticks: timing.duration_ticks,
        nanoseconds: timing.nanoseconds,
    }
}

fn trial_report(
    trial_index: u32,
    samples: Vec<SampleReport>,
    final_diagnostics: FinalDiagnostics,
    final_state_hash: String,
) -> Result<TrialReport> {
    let submit_ns = percentiles(samples.iter().map(|sample| sample.submit_ns))?;
    let wall_ns = percentiles(samples.iter().map(|sample| sample.wall_ns))?;
    let gpu_values = samples
        .iter()
        .filter_map(|sample| sample.gpu_tick_ns)
        .collect::<Vec<_>>();
    ensure!(
        gpu_values.is_empty() || gpu_values.len() == samples.len(),
        "GPU timing availability changed within a trial"
    );
    let gpu_tick_ns = (!gpu_values.is_empty())
        .then(|| percentiles(gpu_values))
        .transpose()?;
    let scheduled_values = samples
        .iter()
        .filter_map(|sample| sample.scheduled_tile_count.map(u64::from))
        .collect::<Vec<_>>();
    ensure!(
        scheduled_values.is_empty() || scheduled_values.len() == samples.len(),
        "scheduled-tile availability changed within a trial"
    );
    let scheduled_tiles = (!scheduled_values.is_empty())
        .then(|| percentiles(scheduled_values))
        .transpose()?;

    let mut by_stage = BTreeMap::<String, Vec<u64>>::new();
    for sample in &samples {
        for stage in &sample.stages {
            by_stage
                .entry(stage.stage.clone())
                .or_default()
                .push(stage.nanoseconds);
        }
    }
    let stage_gpu_ns = by_stage
        .into_iter()
        .map(|(stage, values)| {
            Ok(StagePercentiles {
                stage,
                nanoseconds: percentiles(values)?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(TrialReport {
        trial_index,
        samples,
        submit_ns,
        wall_ns,
        gpu_tick_ns,
        scheduled_tiles,
        stage_gpu_ns,
        final_diagnostics,
        final_state_hash,
    })
}

fn final_diagnostics(counters: DebugCounters, thermal: ThermalDiagnostics) -> FinalDiagnostics {
    FinalDiagnostics {
        material_counts: counters.material_counts,
        invalid_material_count: counters.invalid_count,
        repaired_or_clamped: thermal.repaired_or_clamped,
        phase_transitions: thermal.phase_transitions,
        ignitions: thermal.ignitions,
        extinguishments: thermal.extinguishments,
        burnouts: thermal.burnouts,
        burning_cells: thermal.burning_cells,
        hot_cells: thermal.hot_cells,
        cold_cells: thermal.cold_cells,
    }
}

fn percentiles(values: impl IntoIterator<Item = u64>) -> Result<Percentiles> {
    let mut values = values.into_iter().collect::<Vec<_>>();
    ensure!(
        !values.is_empty(),
        "cannot compute a percentile of no samples"
    );
    values.sort_unstable();
    Ok(Percentiles {
        p50: nearest_rank_sorted(&values, 50, 100),
        p95: nearest_rank_sorted(&values, 95, 100),
    })
}

fn nearest_rank_sorted(values: &[u64], numerator: usize, denominator: usize) -> u64 {
    debug_assert!(!values.is_empty());
    debug_assert!(numerator > 0 && numerator <= denominator);
    let rank = (numerator * values.len()).div_ceil(denominator);
    values[rank - 1]
}

fn build_fixture(scene: Scene) -> Result<Snapshot> {
    let mut cells = vec![Cell::default(); CELL_COUNT as usize];
    let mut occupied = 0_u32;
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            if !scene.occupied(x, y) {
                continue;
            }
            let index = y * WIDTH + x;
            cells[index as usize] = fixture_cell(index);
            occupied += 1;
        }
    }
    ensure!(
        occupied == scene.expected_occupied(),
        "{} generated {occupied} occupied cells, expected {}",
        scene.name(),
        scene.expected_occupied()
    );

    let mut air_cells = vec![AirCell::default(); AIR_COUNT as usize];
    if scene == Scene::AirCheckerboard {
        for ay in 1..AIR_HEIGHT - 1 {
            for ax in 1..AIR_WIDTH - 1 {
                let sign = if (ax + ay) % 2 == 0 { 1.0 } else { -1.0 };
                air_cells[(ay * AIR_WIDTH + ax) as usize] = AirCell {
                    pressure: sign * 4.0,
                    velocity_x: sign,
                    velocity_y: sign * -0.5,
                    ambient_temperature: sign * 40.0,
                };
            }
        }
    }
    Snapshot::new_with_air(WIDTH, HEIGHT, SEED, 0, cells, air_cells)
        .context("construct the exact V2 benchmark fixture")
}

fn fixture_cell(index: u32) -> Cell {
    let hash = counter_hash(index ^ SEED);
    let material_id = 1 + hash % 12;
    let mut cell = default_cell_for_material_id(material_id);
    cell.flags_lifetime |= (hash & 0x1fff) << 16;
    if material_id != MaterialId::Wall as u32 {
        cell.aux = counter_hash(hash ^ 0x9e37_79b9);
    } else if (hash >> 24) & 0xf == 0 {
        const TARGETS: [f32; 4] = [-1.0, 0.0, 1.0, 2.0];
        let velocity_x = TARGETS[((hash >> 8) & 3) as usize];
        let velocity_y = TARGETS[((hash >> 10) & 3) as usize];
        cell.aux = encode_fan_aux(velocity_x, velocity_y);
    }
    cell
}

fn hash_snapshot(snapshot: &Snapshot) -> Result<String> {
    let bytes = encode(snapshot).context("encode exact V2 snapshot for hashing")?;
    Ok(sha256_hex(&bytes))
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    hex_bytes(&digest)
}

fn git_metadata(root: &Path) -> Result<GitMetadata> {
    let commit = command_output(root, "git", &["rev-parse", "HEAD"])?;
    let porcelain = command_output(
        root,
        "git",
        &["status", "--porcelain", "--untracked-files=normal"],
    )?;
    Ok(GitMetadata {
        commit,
        dirty: !porcelain.is_empty(),
        porcelain,
    })
}

fn shader_metadata(root: &Path) -> Result<ShaderMetadata> {
    let path = root.join(SHADER_PATH);
    let bytes = fs::read(&path).with_context(|| format!("read {}", path.display()))?;
    let sha256 = sha256_hex(&bytes);
    let lock = fs::read_to_string(root.join(SHADER_LOCK_PATH)).ok();
    let lock_sha256 = lock.as_deref().and_then(shader_hash_from_lock);
    let lock_matches = lock_sha256.as_deref() == Some(sha256.as_str());
    Ok(ShaderMetadata {
        path: SHADER_PATH.to_owned(),
        sha256,
        lock_sha256,
        lock_matches,
    })
}

fn shader_hash_from_lock(lock: &str) -> Option<String> {
    let prefix = "sand_shaders.spv.sha256 = \"";
    lock.lines().find_map(|line| {
        line.trim()
            .strip_prefix(prefix)
            .and_then(|value| value.strip_suffix('"'))
            .map(str::to_owned)
    })
}

fn device_report(context: &GpuContext) -> DeviceReport {
    let physical = context.device().physical_device();
    let properties = physical.properties();
    let queue_family_index = context.queue().queue_family_index();
    let queue_family = &physical.queue_family_properties()[queue_family_index as usize];
    DeviceReport {
        vendor_id: properties.vendor_id,
        device_id: properties.device_id,
        device_name: properties.device_name.clone(),
        device_type: format!("{:?}", properties.device_type),
        driver_id: properties.driver_id.map(|id| format!("{id:?}")),
        driver_name: properties.driver_name.clone(),
        driver_info: properties.driver_info.clone(),
        driver_version: properties.driver_version,
        api_version: properties.api_version.to_string(),
        device_uuid: properties.device_uuid.map(|bytes| hex_bytes(&bytes)),
        queue_family_index,
        queue_flags: format!("{:?}", queue_family.queue_flags),
        timestamp_valid_bits: queue_family.timestamp_valid_bits,
        timestamp_period_ns: properties.timestamp_period,
        timestamp_compute_and_graphics: properties.timestamp_compute_and_graphics,
        max_compute_work_group_count: properties.max_compute_work_group_count,
    }
}

fn validate_official_device(context: &GpuContext, report: &DeviceReport) -> Result<()> {
    let properties = context.device().physical_device().properties();
    let mut reasons = Vec::new();
    if report.vendor_id != TARGET_VENDOR_ID || report.device_id != TARGET_DEVICE_ID {
        reasons.push(format!(
            "selected PCI device is {:04x}:{:04x}, expected 1002:1900",
            report.vendor_id, report.device_id
        ));
    }
    if properties.driver_id != Some(DriverId::MesaRADV) {
        reasons.push(format!(
            "selected Vulkan driver ID is {:?}, expected MesaRADV",
            properties.driver_id
        ));
    }
    if report.timestamp_valid_bits.is_none() {
        reasons.push("selected queue family exposes no timestamp bits".to_owned());
    }
    if !report.timestamp_compute_and_graphics {
        reasons.push("timestampComputeAndGraphics is false".to_owned());
    }
    if !reasons.is_empty() {
        bail!(
            "refusing official Phase 8 evidence:\n- {}",
            reasons.join("\n- ")
        );
    }
    Ok(())
}

fn environment_snapshot(
    root: &Path,
    device: &DeviceReport,
    warnings: &mut Vec<String>,
) -> EnvironmentSnapshot {
    let kernel = command_output(root, "uname", &["-a"])
        .map_err(|error| warnings.push(format!("could not record kernel: {error}")))
        .ok();
    let rustc_verbose = command_output(root, "rustc", &["-Vv"])
        .map_err(|error| warnings.push(format!("could not record rustc: {error}")))
        .ok();
    let cpu_model = fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|cpuinfo| {
            cpuinfo.lines().find_map(|line| {
                line.strip_prefix("model name\t:")
                    .or_else(|| line.strip_prefix("Hardware\t:"))
                    .map(str::trim)
                    .map(str::to_owned)
            })
        });
    if cpu_model.is_none() {
        warnings.push("could not record CPU model".to_owned());
    }
    let cpu_governors = collect_unique_files(
        "/sys/devices/system/cpu",
        |name| name.starts_with("cpu") && name[3..].chars().all(|ch| ch.is_ascii_digit()),
        "cpufreq/scaling_governor",
    );
    if cpu_governors.is_empty() {
        warnings.push("CPU governor sysfs data unavailable".to_owned());
    }
    let ac_online = collect_power_supply_online();
    if ac_online.is_empty() {
        warnings.push("AC power-state sysfs data unavailable".to_owned());
    }
    let gpu_sysfs = collect_gpu_sysfs(device.vendor_id, device.device_id);
    if gpu_sysfs.is_empty() {
        warnings.push(format!(
            "GPU busy/clock/temperature/DPM sysfs data unavailable for {:04x}:{:04x}",
            device.vendor_id, device.device_id
        ));
    }
    EnvironmentSnapshot {
        kernel,
        rustc_verbose,
        cpu_model,
        cpu_governors,
        ac_online,
        gpu_sysfs,
    }
}

fn collect_unique_files(
    root: &str,
    accepts_entry: impl Fn(&str) -> bool,
    relative: &str,
) -> Vec<String> {
    let mut values = BTreeSet::new();
    let Ok(entries) = fs::read_dir(root) else {
        return Vec::new();
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if accepts_entry(&name)
            && let Some(value) = read_trimmed(entry.path().join(relative))
        {
            values.insert(value);
        }
    }
    values.into_iter().collect()
}

fn collect_power_supply_online() -> BTreeMap<String, String> {
    let mut values = BTreeMap::new();
    let Ok(entries) = fs::read_dir("/sys/class/power_supply") else {
        return values;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let supply_type = read_trimmed(entry.path().join("type"));
        if matches!(supply_type.as_deref(), Some("Mains" | "USB" | "USB_C"))
            && let Some(online) = read_trimmed(entry.path().join("online"))
        {
            values.insert(name, online);
        }
    }
    values
}

fn collect_gpu_sysfs(vendor_id: u32, device_id: u32) -> BTreeMap<String, String> {
    let mut values = BTreeMap::new();
    let Ok(entries) = fs::read_dir("/sys/class/drm") else {
        return values;
    };
    let expected_vendor = format!("0x{vendor_id:04x}");
    let expected_device = format!("0x{device_id:04x}");
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if !name.starts_with("card") || name.contains('-') {
            continue;
        }
        let device = entry.path().join("device");
        if read_trimmed(device.join("vendor")).as_deref() != Some(expected_vendor.as_str())
            || read_trimmed(device.join("device")).as_deref() != Some(expected_device.as_str())
        {
            continue;
        }
        for relative in [
            "gpu_busy_percent",
            "mem_info_vram_used",
            "mem_info_vram_total",
            "pp_dpm_sclk",
            "pp_dpm_mclk",
            "power_dpm_force_performance_level",
        ] {
            if let Some(value) = read_trimmed(device.join(relative)) {
                values.insert(format!("{name}/{relative}"), value);
            }
        }
        if let Ok(hwmons) = fs::read_dir(device.join("hwmon")) {
            for hwmon in hwmons.flatten() {
                let hwmon_name = hwmon.file_name().to_string_lossy().into_owned();
                for relative in [
                    "name",
                    "temp1_input",
                    "temp1_crit",
                    "freq1_input",
                    "power1_average",
                ] {
                    if let Some(value) = read_trimmed(hwmon.path().join(relative)) {
                        values.insert(format!("{name}/{hwmon_name}/{relative}"), value);
                    }
                }
            }
        }
    }
    values
}

fn read_trimmed(path: impl AsRef<Path>) -> Option<String> {
    fs::read_to_string(path)
        .ok()
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
}

fn command_output(root: &Path, program: &str, arguments: &[&str]) -> Result<String> {
    let output = Command::new(program)
        .args(arguments)
        .current_dir(root)
        .output()
        .with_context(|| format!("run {program}"))?;
    ensure!(
        output.status.success(),
        "{program} failed: {}",
        String::from_utf8_lossy(&output.stderr).trim()
    );
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

fn duration_ns(duration: Duration) -> Result<u64> {
    u64::try_from(duration.as_nanos()).context("benchmark duration exceeds u64 nanoseconds")
}

fn write_json(path: &Path, value: &impl Serialize) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("create report directory {}", parent.display()))?;
    }
    let mut bytes = serde_json::to_vec_pretty(value).context("serialize stable JSON report")?;
    bytes.push(b'\n');
    fs::write(path, bytes).with_context(|| format!("write {}", path.display()))
}

fn run_comparison(arguments: CompareArgs) -> Result<()> {
    let dense = read_report(&arguments.dense)?;
    let activity = read_report(&arguments.activity)?;
    let comparison = compare_reports(&dense, &activity, &arguments.dense, &arguments.activity)?;
    write_json(&arguments.output, &comparison)?;
    eprintln!("phase8: wrote {}", arguments.output.display());
    eprintln!(
        "phase8: Activity default promotion {}",
        if comparison.promote_activity_default {
            "passed"
        } else {
            "not earned; Dense remains the default"
        }
    );
    Ok(())
}

fn read_report(path: &Path) -> Result<BenchmarkReport> {
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    serde_json::from_slice(&bytes).with_context(|| format!("decode {}", path.display()))
}

fn compare_reports(
    dense: &BenchmarkReport,
    activity: &BenchmarkReport,
    dense_path: &Path,
    activity_path: &Path,
) -> Result<ComparisonReport> {
    ensure!(
        dense.schema_version == SCHEMA_VERSION && activity.schema_version == SCHEMA_VERSION,
        "comparison requires benchmark schema version {SCHEMA_VERSION}"
    );
    ensure!(
        dense.fixture == FIXTURE_NAME && activity.fixture == FIXTURE_NAME,
        "comparison requires fixture {FIXTURE_NAME}"
    );
    ensure!(
        dense.arguments.schedule == ScheduleName::Dense,
        "dense input is not a Dense report"
    );
    ensure!(
        activity.arguments.schedule == ScheduleName::Activity,
        "activity input is not an Activity report"
    );
    let dense_scenes = dense
        .scenes
        .iter()
        .map(|scene| (scene.name.as_str(), scene))
        .collect::<BTreeMap<_, _>>();
    let activity_scenes = activity
        .scenes
        .iter()
        .map(|scene| (scene.name.as_str(), scene))
        .collect::<BTreeMap<_, _>>();
    ensure!(
        dense_scenes.len() == SCENES.len() && activity_scenes.len() == SCENES.len(),
        "comparison requires all five scenes"
    );

    let mut scenes = Vec::with_capacity(SCENES.len());
    for required in SCENES {
        let dense_scene = dense_scenes
            .get(required.name())
            .with_context(|| format!("dense report is missing {}", required.name()))?;
        let activity_scene = activity_scenes
            .get(required.name())
            .with_context(|| format!("activity report is missing {}", required.name()))?;
        let dense_diagnostics = &dense_scene
            .trials
            .first()
            .with_context(|| format!("dense {} has no trials", required.name()))?
            .final_diagnostics;
        let activity_diagnostics = &activity_scene
            .trials
            .first()
            .with_context(|| format!("activity {} has no trials", required.name()))?
            .final_diagnostics;
        scenes.push(ComparisonScene {
            name: required.name().to_owned(),
            dense_worst_wall_p95_ns: dense_scene.worst_trial_wall_p95_ns,
            activity_worst_wall_p95_ns: activity_scene.worst_trial_wall_p95_ns,
            improvement_basis_points: improvement_basis_points(
                dense_scene.worst_trial_wall_p95_ns,
                activity_scene.worst_trial_wall_p95_ns,
            ),
            fixture_hash_matches: dense_scene.fixture_hash == activity_scene.fixture_hash,
            final_state_hash_matches: dense_scene.final_state_hash
                == activity_scene.final_state_hash,
            final_diagnostics_match: dense_diagnostics == activity_diagnostics,
        });
    }
    let hashes_match = scenes
        .iter()
        .all(|scene| scene.fixture_hash_matches && scene.final_state_hash_matches);
    let diagnostics_match = scenes.iter().all(|scene| scene.final_diagnostics_match);
    let empty_and_localized_improve_at_least_10_percent = scenes
        .iter()
        .filter(|scene| matches!(scene.name.as_str(), "empty_still" | "localized_6_25"))
        .all(|scene| {
            improves_by_at_least_10_percent(
                scene.dense_worst_wall_p95_ns,
                scene.activity_worst_wall_p95_ns,
            )
        });
    let no_scene_regresses_more_than_5_percent = scenes.iter().all(|scene| {
        regresses_by_at_most_5_percent(
            scene.dense_worst_wall_p95_ns,
            scene.activity_worst_wall_p95_ns,
        )
    });
    let activity_meets_100_ms_gate = scenes
        .iter()
        .all(|scene| scene.activity_worst_wall_p95_ns <= WALL_GATE_NS);
    let measured_promotion_rule_passed = hashes_match
        && diagnostics_match
        && empty_and_localized_improve_at_least_10_percent
        && no_scene_regresses_more_than_5_percent
        && activity_meets_100_ms_gate;
    let official_inputs = dense.official_evidence && activity.official_evidence;
    Ok(ComparisonReport {
        schema_version: SCHEMA_VERSION,
        fixture: FIXTURE_NAME.to_owned(),
        dense_report: dense_path.display().to_string(),
        activity_report: activity_path.display().to_string(),
        official_inputs,
        scenes,
        hashes_match,
        diagnostics_match,
        empty_and_localized_improve_at_least_10_percent,
        no_scene_regresses_more_than_5_percent,
        activity_meets_100_ms_gate,
        measured_promotion_rule_passed,
        promote_activity_default: official_inputs && measured_promotion_rule_passed,
    })
}

fn improvement_basis_points(dense: u64, activity: u64) -> i64 {
    if dense == 0 {
        return 0;
    }
    let delta = i128::from(dense) - i128::from(activity);
    let basis_points = delta * 10_000 / i128::from(dense);
    basis_points.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
}

fn improves_by_at_least_10_percent(dense: u64, activity: u64) -> bool {
    dense != 0 && u128::from(activity) * 100 <= u128::from(dense) * 90
}

fn regresses_by_at_most_5_percent(dense: u64, activity: u64) -> bool {
    u128::from(activity) * 100 <= u128::from(dense) * 105
}

fn stage_name(stage: SimulationStage) -> &'static str {
    match stage {
        SimulationStage::ApplyEdits => "apply_edits",
        SimulationStage::ActivityProbe => "activity_probe",
        SimulationStage::ActivityHalo => "activity_halo",
        SimulationStage::IndirectReset => "indirect_reset",
        SimulationStage::ActivityCompact => "activity_compact",
        SimulationStage::MatterP0 => "matter_p0",
        SimulationStage::MatterP1 => "matter_p1",
        SimulationStage::MatterP2 => "matter_p2",
        SimulationStage::MatterP3 => "matter_p3",
        SimulationStage::HeatH0 => "heat_h0",
        SimulationStage::HeatH1 => "heat_h1",
        SimulationStage::HeatV0 => "heat_v0",
        SimulationStage::HeatV1 => "heat_v1",
        SimulationStage::CellAmbientCoupling => "cell_ambient_coupling",
        SimulationStage::ThermalEvaluate => "thermal_evaluate",
        SimulationStage::AirSources => "air_sources",
        SimulationStage::ThermalCommit => "thermal_commit",
        SimulationStage::AirPressure => "air_pressure",
        SimulationStage::AirVelocity => "air_velocity",
        SimulationStage::AirTransport => "air_transport",
        SimulationStage::MaterialStatistics => "material_statistics",
        SimulationStage::ThermalDiagnostics => "thermal_diagnostics",
    }
}

fn hex_bytes(bytes: &[u8]) -> String {
    let mut output = String::with_capacity(bytes.len() * 2);
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for &byte in bytes {
        output.push(HEX[(byte >> 4) as usize] as char);
        output.push(HEX[(byte & 0xf) as usize] as char);
    }
    output
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask lives directly below the workspace root")
        .to_path_buf()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strings(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    #[test]
    fn official_and_smoke_arguments_are_frozen() {
        let dense = parse_benchmark_args(&strings(&["--schedule", "dense"])).unwrap();
        assert_eq!(dense.schedule, ScheduleName::Dense);
        assert_eq!(
            (dense.trials, dense.warmup, dense.samples, dense.validation),
            (3, 64, 200, false)
        );
        assert!(!dense.unofficial && !dense.validation_smoke);

        let smoke = parse_benchmark_args(&strings(&["--validation-smoke"])).unwrap();
        assert_eq!(smoke.schedule, ScheduleName::Activity);
        assert_eq!(
            (smoke.trials, smoke.warmup, smoke.samples, smoke.validation),
            (1, 8, 16, true)
        );
        assert!(smoke.validation_smoke);

        assert!(
            parse_benchmark_args(&strings(&["--schedule", "activity", "--samples", "16"])).is_err()
        );
        assert!(parse_benchmark_args(&strings(&["--validation-smoke", "--warmup", "7"])).is_err());
        assert!(parse_benchmark_args(&strings(&["--schedule", "dense", "--validation"])).is_err());
        assert!(
            parse_benchmark_args(&strings(&[
                "--fixture",
                "phase8_release_v2",
                "--schedule",
                "dense"
            ]))
            .is_err()
        );
        let exploratory = parse_benchmark_args(&strings(&[
            "--schedule",
            "activity",
            "--unofficial",
            "--samples",
            "17",
        ]))
        .unwrap();
        assert_eq!(exploratory.samples, 17);
    }

    #[test]
    fn nearest_rank_percentiles_use_frozen_indices() {
        let values = (1..=200).collect::<Vec<_>>();
        assert_eq!(
            percentiles(values).unwrap(),
            Percentiles { p50: 100, p95: 190 }
        );
        assert!(percentiles(Vec::<u64>::new()).is_err());
    }

    #[test]
    fn fixture_counts_payloads_and_air_checkerboard_are_exact() {
        for scene in SCENES {
            let fixture = build_fixture(scene).unwrap();
            assert_eq!(fixture.width(), WIDTH);
            assert_eq!(fixture.height(), HEIGHT);
            assert_eq!(fixture.seed(), SEED);
            assert_eq!(fixture.tick(), 0);
            assert_eq!(fixture.air_width(), AIR_WIDTH);
            assert_eq!(fixture.air_height(), AIR_HEIGHT);
            assert_eq!(fixture.cells().len(), CELL_COUNT as usize);
            assert_eq!(fixture.air_cells().len(), AIR_COUNT as usize);
            assert_eq!(
                fixture
                    .cells()
                    .iter()
                    .filter(|cell| cell.material_id != 0)
                    .count(),
                scene.expected_occupied() as usize
            );
        }

        let fixture = build_fixture(Scene::AirCheckerboard).unwrap();
        assert_eq!(fixture.air_cells()[0], AirCell::default());
        assert_eq!(
            fixture.air_cells()[(AIR_WIDTH + 1) as usize],
            AirCell {
                pressure: 4.0,
                velocity_x: 1.0,
                velocity_y: -0.5,
                ambient_temperature: 40.0,
            }
        );
        assert_eq!(
            fixture.air_cells()[(AIR_WIDTH + 2) as usize],
            AirCell {
                pressure: -4.0,
                velocity_x: -1.0,
                velocity_y: 0.5,
                ambient_temperature: -40.0,
            }
        );
        assert!(
            fixture.air_cells()[..AIR_WIDTH as usize]
                .iter()
                .all(|air| *air == AirCell::default())
        );
        let last_row = (AIR_HEIGHT as usize - 1) * AIR_WIDTH as usize;
        assert!(
            fixture.air_cells()[last_row..]
                .iter()
                .all(|air| *air == AirCell::default())
        );

        for index in [0, 1, 17, 1_234_567, CELL_COUNT - 1] {
            let cell = fixture_cell(index);
            let hash = counter_hash(index ^ SEED);
            assert_eq!(cell.material_id, 1 + hash % 12);
            assert_eq!(cell.flags_lifetime & 0x1fff_0000, (hash & 0x1fff) << 16);
            if cell.material_id != MaterialId::Wall as u32 {
                assert_eq!(cell.aux, counter_hash(hash ^ 0x9e37_79b9));
            }
        }
    }

    #[test]
    fn fixture_v2_hashes_are_frozen() {
        let actual = SCENES
            .into_iter()
            .map(|scene| hash_snapshot(&build_fixture(scene).unwrap()).unwrap())
            .collect::<Vec<_>>();
        let expected = SCENES
            .into_iter()
            .map(|scene| scene.frozen_hash().to_owned())
            .collect::<Vec<_>>();
        assert_eq!(actual, expected);
    }

    #[test]
    fn promotion_math_is_exact_at_boundaries() {
        assert!(improves_by_at_least_10_percent(100, 90));
        assert!(!improves_by_at_least_10_percent(100, 91));
        assert!(regresses_by_at_most_5_percent(100, 105));
        assert!(!regresses_by_at_most_5_percent(100, 106));
        assert_eq!(improvement_basis_points(100, 90), 1_000);
        assert_eq!(improvement_basis_points(100, 105), -500);
    }

    #[test]
    fn shader_lock_hash_parser_is_exact() {
        let lock = "sand_shaders.spv.sha256 = \"0123abcd\"\n";
        assert_eq!(shader_hash_from_lock(lock).as_deref(), Some("0123abcd"));
        assert_eq!(shader_hash_from_lock("other = \"0123\""), None);
    }

    #[test]
    fn stage_names_cover_the_public_telemetry_enum() {
        let all = [
            SimulationStage::ApplyEdits,
            SimulationStage::ActivityProbe,
            SimulationStage::ActivityHalo,
            SimulationStage::IndirectReset,
            SimulationStage::ActivityCompact,
            SimulationStage::MatterP0,
            SimulationStage::MatterP1,
            SimulationStage::MatterP2,
            SimulationStage::MatterP3,
            SimulationStage::HeatH0,
            SimulationStage::HeatH1,
            SimulationStage::HeatV0,
            SimulationStage::HeatV1,
            SimulationStage::CellAmbientCoupling,
            SimulationStage::ThermalEvaluate,
            SimulationStage::AirSources,
            SimulationStage::ThermalCommit,
            SimulationStage::AirPressure,
            SimulationStage::AirVelocity,
            SimulationStage::AirTransport,
            SimulationStage::MaterialStatistics,
            SimulationStage::ThermalDiagnostics,
        ];
        let names = all.into_iter().map(stage_name).collect::<BTreeSet<_>>();
        assert_eq!(names.len(), 22);
    }
}
