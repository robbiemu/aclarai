# Installing aclarai offline

Start with the archive and checksum from the [main GitHub Release](https://github.com/robbiemu/aclarai/releases). Confirm its tag, source revision and build provenance through a trusted connection. Compare the archive's SHA-256 with the approved value **before extracting or running any file**. A checksum distributed alongside a substituted download cannot establish its origin. Copy the verified archive to the offline machine.

Use a new directory outside any vault. Extract the ZIP there. From the extracted directory run the following commands with Python 3.11 or newer on macOS or Linux. Keep the virtual environment outside the kit.

```sh
python3 -I -B verify.py
python3 -m venv ../aclarai-env
. ../aclarai-env/bin/activate
python -m pip install --no-index --find-links ./wheels --only-binary=:all: --require-hashes -r requirements/default.txt
python -m pip check
mkdir ../aclarai-trial
cd ../aclarai-trial
aclarai init
aclarai doctor --offline
```

Choose exactly one requirements file at install time. `default.txt` contains six platform-independent client wheels. `neo4j.txt` adds the graph adapter and driver. `extraction.txt` adds raw input and injected Claimify completion. `full.txt` includes both options. The native extraction wheels cover standard CPython 3.11–3.14 on macOS 11+ arm64 or Intel, and glibc Linux 2.17+ x86-64 or arm64. Other platforms require a separately validated kit. Third-party licenses travel inside the original wheels. The optional Hindsight server extension, model runtimes, graph database and service credentials are administered separately.

`doctor --offline` validates configuration and installed capabilities. It cannot establish service readiness. Supply a private reader file and configure an existing, appropriately restricted endpoint before running `aclarai doctor` and `aclarai preview`. Keep the scratch workspace and credentials outside the kit. To switch versions, stop any follower, save the complete private workspace, keep the old environment, install into a fresh one and verify the preview before resuming. See the release migration guide before rolling back changes to state.
