<div class="annotate">

<ul>
    <li class='no-bullet'><span class="key-leaf">seed</span>: <span class="value">int</span></li>
    <li class='no-bullet'><span class="key-leaf">deterministic</span>: <span class="value">bool (1)</span></li>
    <li class='no-bullet'><span class="key-leaf">num_epochs</span>: <span class="value">int</span></li>
    <li class='no-bullet'><span class="key-leaf">patience</span>: <span class="value">int</span></li>
    <li class='no-bullet'><span class="key-leaf">lr</span>: <span class="value">float</span></li>
    <li class='no-bullet'><span class="key-leaf">weight_decay</span>: <span class="value">float</span></li>
    <li class='no-bullet'><span class="key-leaf">node_hid_dim</span>: <span class="value">int (2)</span></li>
    <li class='no-bullet'><span class="key-leaf">node_out_dim</span>: <span class="value">int (3)</span></li>
    <li class='no-bullet'><span class="key-leaf">grad_accumulation</span>: <span class="value">int (4)</span></li>
    <li class='no-bullet'><span class="key-leaf">stable_optim</span>: <span class="value">bool (5)</span></li>
    <li class='no-bullet'><span class="key-leaf">inference_device</span>: <span class="value">str (6)</span></li>
    <li class='no-bullet'><span class="key-leaf">fuse_duplicate_edges_training</span>: <span class="value">bool (7)</span></li>
    <li class='no-bullet'><span class="key-leaf">used_method</span>: <span class="value">str (8)</span></li>
    <li class='bullet'><span class="key">captain</span>
    <ul>
        <li class='no-bullet'><span class="key-leaf">event_details</span>: <span class="value">bool (9)</span></li>
        <li class='no-bullet'><span class="key-leaf">process_ids</span>: <span class="value">bool (10)</span></li>
        <li class='no-bullet'><span class="key-leaf">attenuation</span>: <span class="value">float (11)</span></li>
        <li class='no-bullet'><span class="key-leaf">decay</span>: <span class="value">float (12)</span></li>
        <li class='no-bullet'><span class="key-leaf">alpha_reg</span>: <span class="value">float (13)</span></li>
        <li class='no-bullet'><span class="key-leaf">gamma_reg</span>: <span class="value">float (14)</span></li>
        <li class='no-bullet'><span class="key-leaf">tau_reg</span>: <span class="value">float (15)</span></li>
    </ul>
    </li>
    <li class='bullet'><span class="key">rules</span>
    <ul>
        <li class='no-bullet'><span class="key-leaf">ruleset</span>: <span class="value">str (16)</span></li>
        <li class='no-bullet'><span class="key-leaf">tag_reset</span>: <span class="value">str (17)</span></li>
    </ul>
    </li>
    <li class='bullet'><span class="key">threatrace</span>
    <ul>
        <li class='no-bullet'><span class="key-leaf">ratio_threshold</span>: <span class="value">float (18)</span></li>
        <li class='no-bullet'><span class="key-leaf">max_submodels</span>: <span class="value">int (19)</span></li>
        <li class='no-bullet'><span class="key-leaf">max_retrain_epochs</span>: <span class="value">int (20)</span></li>
        <li class='no-bullet'><span class="key-leaf">retrain_loss_threshold</span>: <span class="value">float (21)</span></li>
        <li class='no-bullet'><span class="key-leaf">max_rounds_without_progress</span>: <span class="value">int (22)</span></li>
    </ul>
    </li>
    <li class='bullet'><span class="key">ocrapt_early_stop</span>
    <ul>
        <li class='no-bullet'><span class="key-leaf">enabled</span>: <span class="value">bool (23)</span></li>
        <li class='no-bullet'><span class="key-leaf">patience</span>: <span class="value">int</span></li>
        <li class='no-bullet'><span class="key-leaf">min_delta</span>: <span class="value">float</span></li>
        <li class='no-bullet'><span class="key-leaf">max_delta</span>: <span class="value">float</span></li>
    </ul>
    </li>
    <li class='bullet'><span class="key">encoder</span>
    <ul>
        <li class='no-bullet'><span class="key-leaf">dropout</span>: <span class="value">float</span></li>
        <li class='no-bullet'><span class="key-leaf">used_methods</span>: <span class="value">str (24)</span></li>
        <li class='no-bullet'><span class="key-leaf">x_is_tuple</span>: <span class="value">bool (25)</span></li>
    </ul>
    </li>
    <li class='bullet'><span class="key">decoder</span>
    <ul>
        <li class='no-bullet'><span class="key-leaf">used_methods</span>: <span class="value">str (26)</span></li>
        <li class='no-bullet'><span class="key-leaf">use_few_shot</span>: <span class="value">bool (27)</span></li>
        <li class='bullet'><span class="key">few_shot</span>
        <ul>
            <li class='no-bullet'><span class="key-leaf">include_attacks_in_ssl_training</span>: <span class="value">bool</span></li>
            <li class='no-bullet'><span class="key-leaf">freeze_encoder</span>: <span class="value">bool</span></li>
            <li class='no-bullet'><span class="key-leaf">num_epochs_few_shot</span>: <span class="value">int</span></li>
            <li class='no-bullet'><span class="key-leaf">patience_few_shot</span>: <span class="value">int</span></li>
            <li class='no-bullet'><span class="key-leaf">lr_few_shot</span>: <span class="value">float</span></li>
            <li class='no-bullet'><span class="key-leaf">weight_decay_few_shot</span>: <span class="value">float</span></li>
            <li class='bullet'><span class="key">decoder</span>
            <ul>
                <li class='no-bullet'><span class="key-leaf">used_methods</span>: <span class="value">str</span></li>
            </ul>
            </li>
        </ul>
        </li>
    </ul>
    </li>
</ul>

</div>

1. Whether to force PyTorch to use deterministic algorithms.<br>
2. Number of neurons in the middle layers of the encoder.<br>
3. Number of neurons in the last layer of the encoder.<br>
4. Number of epochs to gather gradients before backprop.<br>
5. Use AdamW + warmup cosine schedule + gradient clipping for stable training.<br>
6. Device used during testing.<br><br><b>Available options (one selection)</b>:<br>`cpu`<br>`cuda`
7. During training only, keeps one edge per (source, destination) pair in each batch, so that repeated events between the same entities count once in the loss.<br>
8. Which training pipeline use.             `threatrace` trains ThreaTrace's successive submodels (see `training.threatrace`).             `rules` trains no model and detects attacks with the rules of `training.rules.ruleset`.             `captain` learns the parameters of the rules of CAPTAIN (see `training.captain`).<br><br><b>Available options (one selection)</b>:<br>`default`<br>`pretrained`<br>`threatrace`<br>`rules`<br>`captain`
9. Reads the events from the `event_details_table` of the dataset, which has the                     names of objects at the time of each event and the arguments of system calls.                     Otherwise, the `event_table` is used and the alarms on arguments are never raised.<br>
10. Identifies processes by their system identifiers, in the `process_details_table`                     of the dataset, as the original implementation. A new process then inherits the tags                     of the last one with the same identifier if its exit was not logged, even if the                     identifier was reused by another program. Otherwise, each node is a process.<br>
11. Integrity and confidentiality that a file gains over the benign process that                     writes it (half of it for suspect processes). 0 disables it.<br>
12. Speed at which the tags of processes recover with time. 0 disables it.<br>
13. Regularization of the initial integrity of files and addresses towards their                     default values.<br>
14. Regularization of the propagation rates of events towards 1.<br>
15. Regularization of the alarm thresholds towards 0.5.<br>
16. Rules used by `used_method: rules`: the name of a ruleset of `config/rules/`, or                     the path of a yml file.<br>
17. When nodes lose the tags they got from the events: after each time window, after                     each day, or never (tags are kept over all the days of the split).<br><br><b>Available options (one selection)</b>:<br>`window`<br>`day`<br>`never`
18. ThreaTrace's `thre`: a node is explained by a submodel when its type is predicted                     with a top-1 / top-2 probability ratio of at least this value. Anomalous nodes are                     those no submodel explains (used by `threshold_method: threatrace`).<br>
19. Maximum number of submodels trained by `used_method: threatrace`.<br>
20. Maximum number of epochs to train each submodel after the first one.<br>
21. Training of a submodel after the first one stops once its mean loss on the nodes                     not yet explained is below this value.<br>
22. Training stops after this number of consecutive rounds where the submodel                     explains no new training node.<br>
23. Off by default, no-op unless set.<br>
24. First part of the neural network. Usually GNN encoders to capture complex patterns.<br><br><b>Available options (multi selection)</b>:<br>`tgn`<br>`graph_attention`<br>`sage`<br>`gcn`<br>`node_id_embedding`<br>`snapshot_gru`<br>`textrcnn`<br>`lares`<br>`egraphsage`<br>`argus`<br>`shadewatcher`<br>`gat`<br>`gin`<br>`rgcn`<br>`rgcn_per_type`<br>`sum_aggregation`<br>`rcaid_gat`<br>`magic_gat`<br>`glstm`<br>`custom_mlp`<br>`none`<br>`hetero_graph_transformer`
25. Whether to consider nodes differently when being source or destination.<br>
26. Second part of the neural network. Usually MLPs specific to the downstream task (e.g. reconstruction of prediction)<br><br><b>Available options (multi selection)</b>:<br>`predict_edge_supervised`<br>`predict_edge_type`<br>`predict_node_type`<br>`predict_process_tag`<br>`predict_masked_struct`<br>`detect_edge_few_shot`<br>`predict_edge_contrastive`<br>`deep_graph_infomax`<br>`predict_snapshot_embedding`<br>`reconstruct_node_features`<br>`reconstruct_node_embeddings`<br>`autoencode_edge_embeddings`<br>`reconstruct_edge_embeddings`<br>`reconstruct_masked_features`<br>`one_class`
27. Old feature: need some work to update it.<br>
