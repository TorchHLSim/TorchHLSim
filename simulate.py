"""Command-line entry point for the TorchHLSim simulator."""

import time

PROGRAM_STARTED_AT = time.perf_counter()

from torchhlsim.simulate import (
    BUILTIN_ALGORITHMS as BUILTIN_ALGORITHMS,
    check_output_not_input as check_output_not_input,
    main,
    raise_for_invalid as raise_for_invalid,
    run_simulation as run_simulation,
    simulate_groups as simulate_groups,
    write_summary_json as write_summary_json,
)


if __name__ == "__main__":
    main(PROGRAM_STARTED_AT)
