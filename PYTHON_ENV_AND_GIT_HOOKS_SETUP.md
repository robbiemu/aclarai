# Contributor environments and Git hooks

Use the [client tutorial](README.md#try-two-conversations) to work with exported chats. This guide is for source contributors.

## Select a development environment

- For an individual library, install its matching first-party wheels and test dependencies in a fresh environment. Follow the component's README.
- For a complete release build, use the nine sibling checkouts and pinned builder in the [release procedure](release/README.md#build-and-test). The client project is `components/`.
- For legacy services, [stage the exact verified wheels](release/README.md#legacy-service-development) in `release/vendor/` and use the root uv workspace. The frozen lock covers all service packages. Use the reviewed offline test runner with synthetic fixtures. Some unselected suites can contact databases or model providers.

Keep virtual environments, source exports, private profiles, service settings and generated data out of commits.

## Optional hooks

Review [the hook configuration](.pre-commit-config.yaml) and its pinned revisions first. A contributor who wants local pre-commit hooks can run `pre-commit install` from the repository root with the development environment active. Hook setup can download third-party code. Run `pre-commit run` against staged changes and inspect any formatting or automated fixes before committing. Use the coordinated release checks for distribution acceptance.
