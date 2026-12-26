---
title: Rule-based detection
description: Detect attacks with rules instead of a trained model, follow the flow of untrusted data between processes and files, and write your own rulesets in YAML.
status: new
---

# Rule-based detection

The `rules` system trains no model: it raises an alert when an event matches a rule. Rules run on the same graphs as the other systems and are evaluated the same way, so their results can be compared.
{ .lead }

```shell
pidsmaker rules CADETS_E3 --cpu          # provenance datasets
pidsmaker rules_network LANL --cpu       # network datasets
```

Rules can use **tags**, which follow the flow of information. With the default ruleset, data received from an external address is `untrusted_data`: the tag passes to the process that receives it, to the files this process writes, and an alert is raised when such a file is executed.

## Default rulesets

Rulesets are in `config/rules/`.

### Provenance datasets

The default ruleset is `information_flow`. The rules are adapted from [SLEUTH](https://www.usenix.org/conference/usenixsecurity17/technical-sessions/presentation/hossain) and contain no attack-specific indicators.

| Rule | Alert |
|---|---|
| `untrusted_execution` | A process executes a file containing data from an external address |
| `system_modification` | A process running untrusted code writes to a system file |
| `secret_leak` | A process running untrusted code that has read secrets writes to an external address |

It needs datasets that record the remote IP addresses and the execution of files:

| Datasets | Default ruleset |
|---|---|
| CADETS, THEIA, FIVEDIRECTIONS, ATLASv2, Carbanakv2 | Applies |
| CLEARSCOPE, TRACE | Runs but never raises an alert: remote IP addresses (CLEARSCOPE, TRACE_E3) or executed files (TRACE) are not recorded |
| OpTC (host events) | Stops with an error: the execution of files is not recorded |

### Network datasets

The default ruleset of `rules_network` is `lateral_movement`, from techniques of [MITRE ATT&CK](https://attack.mitre.org/):

| Rule | Dataset | Alert |
|---|---|---|
| `new_logons` | LANL | A user account logs on from a host to many hosts it never logged on to |
| `password_spraying` | LANL | Logons from a host fail on many hosts |
| `brute_force` | LANL | Many logons from a host fail on the same host |
| `new_remote_services` | OPTC_NET | A host reaches the remote services (SSH, SMB, RDP...) of many hosts it never reached |
| `network_scan` | OPTC_NET | A host reaches many hosts it never reached |

"Many" is one more than the highest count of the training and validation days, which are benign. The test days were not used to choose the rules or their counts.

## Writing a ruleset

A ruleset is a YAML file, used by giving its path:

```shell
pidsmaker rules CADETS_E3 --cpu --training.rules.ruleset=my_rules.yml
```

```yaml title="my_rules.yml"
nodes:                      # named sets of nodes
  external_address:
    type: netflow
    external: True
  temporary_file:
    type: file
    path: ^/(tmp|var/tmp)/

edges:                      # named lists of edge types
  receive: EVENT_READ, EVENT_RECVFROM, EVENT_RECVMSG

tags:                       # follow the events, from source to destination
  downloaded:
    initial: external_address
    propagate: receive, EVENT_WRITE

rules:                      # events that raise an alert
  dropper:
    description: A downloaded temporary file is executed
    edges: EVENT_EXECUTE
    src: downloaded, temporary_file
    score: 1.0
```

| Section | Content |
|---|---|
| `nodes` | `type` is the node type, and each attribute (`path` and `cmd_line` of `subject`, `path` of `file`, `remote_ip`, `remote_port`... of `netflow`) is a regex searched in its value. All of them must match. A list of definitions selects the nodes matching any of them. `external: True` selects the netflows with a remote IP outside the monitored networks. |
| `tags` | `initial` lists the sets whose nodes have the tag from the start. `propagate` lists the edge types along which the source gives its tag to the destination. |
| `rules` | `edges` is required, and an event must match all the other conditions of the rule. |

A rule can have these conditions and effects:

| Key | Meaning |
|---|---|
| `src`, `dst` | Sets and tags that the source and the destination must **all** have, or not have with `not` (e.g. `src: downloaded, not temporary_file`) |
| `where` | Attributes of the event: one of the listed values (`success: Fail`, `dst_port: "22, 445"`), any other value with `not` (`src_user_kind: not computer`), or a comparison for numbers (`bytes: ">= 1e6"`). Only network datasets have event attributes, listed in `pidsmaker/config/schemas.py`. |
| `new: True` | No such event (same `edges` and `where`) between these two nodes on the training days. Only useful for nodes that last, such as hosts: processes and files are often new. |
| `count` | Enough such events happened recently. `{by: src, distinct: dst, minutes: 60, at_least: 9}` is a source reaching at least 9 different destinations in an hour. Without `distinct`, events are counted. |
| `score` | Score of the alert, 1 by default |
| `tag_src`, `tag_dst` | Tags given to the two nodes of a matching event, for attacks in several steps |

For example, a host that fails to log on to 20 others in 10 minutes:

```yaml title="failed_logons.yml"
rules:
  failed_logons:
    edges: LogOn
    where: {success: Fail}
    count: {by: src, distinct: dst, minutes: 10, at_least: 20}
```

Edges follow the flow of information: reading and executing a file are edges from the file to the process, writing is an edge from the process to the file. The edge types of each dataset are in `pidsmaker/config/schemas.py`, and types that a dataset doesn't have are ignored.

!!! warning "Rules written from the attacks"
    Rules that name the files or addresses of the attacks of a dataset detect them perfectly, which says nothing about their value. Write them from general knowledge of attacks, and check the number of alerts on the validation days, which are benign.

## Scores and alerts

The score of an event is the sum of the scores of the rules it matches, and 0 otherwise. The score of a rule with a `count` grows with the count: twice `at_least` gives twice the score. With `threshold_method: fixed_zero`, the default, every alert is a detection. `max_val_loss` only keeps the alerts that score higher than those of the validation days.

Many events share the same score, so metrics based on a ranking (ADP, AP@k) partly depend on the arbitrary order of nodes with equal scores. Give higher `score`s to the rules you trust most to rank their alerts first.

The alerts are saved in the folder of the training task, in `alerts/val.csv` and `alerts/test.csv`: the rule, the two nodes, the time of the first event, the number of events and the highest score.

| Argument | Description |
|---|---|
| `training.rules.ruleset` | Name of a ruleset of `config/rules/`, or path of a YAML file. Editing a ruleset runs the detection again. |
| `training.rules.tag_reset` | When nodes lose the tags they got from events: after each `window`, after each `day` (default) or `never`. Longer memory follows slower attacks but spreads tags to more nodes. |

## In a benchmark

Rules have no hyperparameters to search, and always give the same results:

```yaml
systems:
  rules: {search: none}
```

See [Build a leaderboard](../guide/run-benchmark.md).
