"""A Cairn dispatcher configuration for Prism investigations.

Cairn (github.com/oritera/Cairn, AGPL-3.0, installed separately) schedules workers over a fact-intent blackboard.
Here its Claude Code workers only *reason*: they read the board, propose which parts to switch off next, and decide
when the goal is met. They are given no explore tasks, so every intent is executed by the Prism process that holds
the streamed model (``prism frontier ... --cairn URL --reasoner cairn``), and every fact on the board is a measurement.

    cairn serve                                         # the blackboard
    prism cairn-config -o dispatch.yaml && cairn dispatch --config dispatch.yaml
    prism frontier openai/gpt-oss-120b "The capital of France is" --cairn http://127.0.0.1:8000 --reasoner cairn
"""


def dispatch_yaml(server: str = "http://127.0.0.1:8000", workers: int = 1) -> str:
    return f"""# Prism on Cairn: Claude Code workers reason, the Prism process measures.
server: "{server}"
runtime:
  execution: local
  worker_healthcheck: disabled
  max_workers: {workers}
  max_running_projects: 1
  max_project_workers: {workers}
  interval: 3
  healthcheck_timeout: 15
  prompt_group: "default"
tasks:
  bootstrap:
    timeout: 120
    conclude_timeout: 30
  reason:
    timeout: 240
  explore:
    timeout: 600
    conclude_timeout: 120
local:
  completed_action: keep
workers:
  - name: "claude-reasoner"
    type: "claudecode"
    task_types: [reason]
    max_running: {workers}
    priority: 0
"""
