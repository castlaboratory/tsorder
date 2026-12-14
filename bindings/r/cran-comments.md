This is a patch release (0.1.0 -> 0.1.1) fixing the installation failures
reported on the CRAN check page (r-devel-linux-x86_64-fedora-clang) and
under 'Additional issues' (M1mac).

Both had the same cause: after building the static library, src/Makevars
ran a development helper (`cargo run --bin document`) that regenerates
R/extendr-wrappers.R. The helper links against libR, so it failed where
libR is not on the default library path ("cannot find -lR" on Fedora,
"Library not loaded: libR.dylib" on macOS). It also wrote into the package
sources during installation. R/extendr-wrappers.R ships pre-generated, so
the step is not needed to install: it now runs only in development builds
(NOT_CRAN set) and a plain installation builds the static library and
nothing else.

## R CMD check results

0 errors | 0 warnings | 1 note (local, R CMD check --as-cran on the built
tarball, with NOT_CRAN unset):

* "Days since last update: 0" - this update follows the acceptance of
  0.1.0 immediately because it fixes the installation failures above, as
  requested by the CRAN team (deadline 2027-01-11).

The install log of that check confirms the helper is no longer built or
run.

## Test environments

* local macOS (R 4.6.0).

## Rust

The package follows the CRAN policy for Rust: SystemRequirements declares
Cargo and rustc (>= 1.81); the tsorder-core crate is vendored inside the
package (src/rust) and all remaining crate dependencies are vendored in
src/rust/vendor.tar.xz (rextendr), so the build needs no network access;
compilation uses at most two jobs.
