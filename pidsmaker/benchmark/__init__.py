"""Benchmarks of systems on datasets: `pidsmaker benchmark run|status|leaderboard|upload|specs`.

- spec.py: the benchmark specs (config/benchmark/*.yml) and the coordinate search;
- runner.py: runs the jobs (one per system and dataset), resumable, and bundles the best config
  of each job (weights, config, command, scores, score distribution, versions);
- leaderboard.py: the leaderboard of a benchmark (the data of the leaderboard page of the docs)
  and the tuned configs loaded by `--tuned`;
- upload.py: publishes the bundles to a Hugging Face model repository;
- cli.py: the `pidsmaker benchmark` command.

See the "Run a benchmark" page of the docs.
"""
