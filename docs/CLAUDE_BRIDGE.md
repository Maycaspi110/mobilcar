# Claude Code ↔ Mobilcar GitHub bridge

This repository includes a GitHub Actions workflow that lets Claude Code respond to comments containing `@claude`.

## One-time setup (repository admin required)

1. Install the official **Claude GitHub App** for `Maycaspi110/mobilcar` and grant it access to this repository:
   https://github.com/apps/claude
2. In GitHub, open **Settings → Secrets and variables → Actions → New repository secret**.
3. Add a secret named `ANTHROPIC_API_KEY` with an API key from the Claude Console.
4. Merge the pull request that adds `.github/workflows/claude-agent.yml`.
5. In a GitHub Issue or Pull Request comment, write `@claude` followed by the task.

Claude will run in GitHub Actions, inspect the repository, and reply in the same conversation. It can also create commits/branches and pull requests when asked.

## Example for Visual Odometry

Open a GitHub Issue titled **Visual Odometry – implementation task** and write:

```text
@claude Read AGENTS.md, CLAUDE.md and the Visual Odometry specification attached to this issue.
First inspect the current implementation and report what can be reused.
Do not modify the live driving/control pipeline. Work offline only.
Propose a staged implementation and tests; do not start implementation until I approve the plan.
```

## Important boundaries

- This is an asynchronous GitHub-based handoff, not a live connection to a Claude chat window in VS Code.
- The workflow only starts for comments containing `@claude`. Claude Code's action also checks that the commenter has repository write access.
- The workflow grants Claude write permissions to repository contents, Issues, and Pull Requests so it can implement requested changes. Review all generated commits and pull requests before merging.
- Never put API keys in repository files or comments; use GitHub Actions Secrets.
- The workflow uses the `ANTHROPIC_API_KEY` secret. If you prefer authenticating with a Claude subscription token instead, the workflow input must be changed to `claude_code_oauth_token` and the matching `CLAUDE_CODE_OAUTH_TOKEN` repository secret must be configured.
