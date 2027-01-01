"""CAPTAIN (Wang et al., NDSS 2025): tag propagation and alarm rules tuned by gradient descent.

Events are replayed one by one. Each process and object carries integrity and confidentiality
tags, which events propagate, and an alarm is raised when a tag falls below a threshold. Three sets
of parameters are learned on benign days, from the false alarms they raise:

- `alpha`: the initial integrity of the files and addresses, by name (A in the paper);
- `lam`: how much of its tag an entity keeps when an event propagates another one to it, by event
  (1 - G in the paper);
- `tau`: the alarm thresholds, by event (T in the paper).

An event is identified by the names of its entities and its type, e.g. (sshd, read, /etc/passwd).

- `stream`: the events, compiled to arrays once as training replays them at each epoch.
- `engine`: the replay of a stream: tags, alarms and gradients.
- `parameters`: the learned parameters and their update.

Derived from the implementation of the authors, https://github.com/LexusWang/CAPTAIN (Apache License
2.0), rewritten to replay events faster and to read the datasets of PIDSMaker.
"""
