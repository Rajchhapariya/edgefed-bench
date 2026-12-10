// EdgeFed-Bench v2 report. Every number comes from metrics.typ and tables.typ,
// which experiments/make_report_assets.py writes from results/results.duckdb.

#import "metrics.typ": m
#import "tables.typ": table_1_robustness, table_2_precision, table_3_wrong_f, table_4_multikrum, table_stats, table_assumed_f, table_mechanism, table_strong, table_calibration, table_calibrated, table_weighted, table_alpha, table_bits, table_cnn, table_cifar, table_long, table_tuning, table_tuned

// ---------------------------------------------------------------- page and type
#set document(title: "8-Bit Quantization of Client Updates and Byzantine-Robust Aggregation: A Simulation Study", author: "Raj Chhapariya")
#set page(
  paper: "a4",
  margin: (x: 2.3cm, top: 2.4cm, bottom: 2.4cm),
  numbering: "1",
  number-align: center,
)
#set text(font: "New Computer Modern", size: 10pt, lang: "en")
#set par(justify: true, leading: 0.58em, spacing: 0.9em, first-line-indent: 1.2em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => block(above: 1.5em, below: 0.8em)[#set text(size: 11.5pt, weight: "bold"); #it]
#show heading.where(level: 2): it => block(above: 1.2em, below: 0.65em)[#set text(size: 10pt, weight: "bold"); #it]
#set math.equation(numbering: "(1)")
#set list(indent: 1em)
#set enum(indent: 1em)
#show raw.where(block: true): set text(size: 8.5pt)
#show link: set text(fill: rgb("#1f3a93"))
#show ref: set text(fill: rgb("#1f3a93"))

// Figures and tables: captions above tables, below figures, booktabs-style rules.
#set figure(gap: 0.7em)
#show figure.where(kind: table): set figure.caption(position: top)
#show figure.caption: set text(size: 9pt)
#show figure.caption: it => [*#it.supplement #context it.counter.display(it.numbering).* #it.body]
#show figure: set block(above: 1.4em, below: 1.4em)
#set table(align: (x, y) => if x == 0 { left } else { center })
#show table: set text(size: 8.4pt, hyphenate: false)
#show table: set par(justify: false)
#show figure.caption: set par(justify: true, first-line-indent: 0em)
#show table: t => block(width: 100%, stroke: (bottom: 0.8pt))[#t]
#show "+-": sym.plus.minus

// ---------------------------------------------------------------- title block
#align(center)[
  #v(0.4cm)
  #text(size: 16pt, weight: "bold")[8-Bit Quantization of Client Updates and \ Byzantine-Robust Aggregation: A Simulation Study]
  #v(0.5cm)
  #text(size: 11pt)[Raj Chhapariya]
  #v(0.1cm)
  #text(size: 9pt)[#link("https://github.com/Rajchhapariya/edgefed-bench")[github.com/Rajchhapariya/edgefed-bench] #h(0.6em) | #h(0.6em) December 2026]
  #v(0.5cm)
]

#pad(x: 1.2cm)[
  #align(center)[#text(size: 10pt, weight: "bold")[Abstract]]
  #v(0.1cm)
  #set text(size: 9pt)
  #set par(first-line-indent: 0em)
  Federated learning clients can quantize their model updates to shrink what they upload, and servers can use Byzantine-robust aggregators to resist malicious clients. Robust aggregators decide what to keep by comparing updates, so quantization error could change their behaviour. In a simulation with 20 non-IID clients on Fashion-MNIST, we compare uniform symmetric 8-bit quantization (INT8) with 32-bit floats for Multi-Krum, coordinate-wise median and coordinate-wise trimmed mean, over #m.all_runs runs. INT8 cuts the upload by #m.savings%. Under an analysis plan fixed before the last ten of #m.grid_seeds paired seeds were run, with Holm correction over #m.stat_n_robust settings, INT8 lowers final accuracy significantly in #m.stat_coordinate_n_sig of #m.stat_coordinate_n settings for coordinate median, #m.stat_trimmed_n_sig of #m.stat_trimmed_n for trimmed mean and #m.stat_multikrum_n_sig of #m.stat_multikrum_n for Multi-Krum. The losses are small: the 95% confidence interval lies within #sym.plus.minus#m.stat_margin points in #m.stat_n_equiv_robust of #m.stat_n_robust settings, and the largest mean loss is #m.stat_max_abs_robust points. Without attackers, the INT8 cost to trimmed mean grows with the number of values it trims. Logged distances show that the INT8 error of an update is #m.mech_signflip_int8_err_ratio times the distance between two honest updates, so it does not hide sign-flip attackers from Multi-Krum. ALIE and IPM at their published strengths barely affect even undefended FedAvg in this setup; at strengths chosen by a fixed rule, Multi-Krum rejects every ALIE update. A CIFAR-10 check with #m.cifar_seeds seeds shows the same direction for coordinate median.

  #v(0.15cm)
  *Keywords:* federated learning, Byzantine robustness, quantization, communication efficiency, non-IID data
]

#v(0.3cm)

// ---------------------------------------------------------------- 1
= Introduction

In federated learning, clients train on their own data and send only model updates to a server, which combines them into a global model (McMahan et al., 2017). Uploading those updates is often the expensive direction, so clients may compress them (Konečný et al., 2016). Plain averaging also trusts every client: FedAvg takes the mean of all updates, so one arbitrary update can move the result anywhere (Blanchard et al., 2017). Byzantine-robust aggregators address this by comparing updates and discarding or down-weighting outliers.

Quantizing updates to INT8 cuts the upload by #m.savings%, but it adds a rounding error to every coordinate. Since robust aggregators work by comparing updates, that error could in principle change what they keep. Our research question is:

#pad(x: 1.2em)[_Does uniform symmetric INT8 quantization of client updates reduce the final accuracy or the attacker rejection of Multi-Krum, coordinate-wise median and coordinate-wise trimmed mean under non-IID Dirichlet label skew ($alpha = 0.5$)?_]

This is a simulation study. All clients run on one CPU; we measure update sizes in bytes, not transfer times or energy on devices. Our contributions are:

+ A simulation study of #m.all_runs runs with a fixed seed protocol, stored in one DuckDB file from which every number in this report is generated.
+ A test of the INT8 effect under an analysis plan written into the repository before the last ten seeds were run. INT8 has no detectable effect on Multi-Krum and a small, consistent cost for the two coordinate-wise rules (@sec-stats).
+ Clean runs in which the server expects attackers, showing that the INT8 cost to trimmed mean grows with how much it trims (@sec-assumedf).
+ Per-round distance measurements that explain why INT8 does not hide distance-based attackers (@sec-mech).
+ ALIE and IPM at their published strengths and at strengths chosen by a fixed rule, plus checks of label skew, 4-bit and 1-bit updates, a CNN, CIFAR-10, sample-weighted FedAvg, longer training and hyperparameters (@sec-ext).

We propose no new method. Prior work designs compressed robust algorithms and proves rates (@sec-related); we measure what happens with plain quantization and standard aggregators.

// ---------------------------------------------------------------- 2
= Setup <sec-setup>

== Data and partitioning
We use Fashion-MNIST (Xiao et al., 2017): 60,000 training images, 10,000 test images, 10 classes. The training set is split across $N = 20$ clients with a Dirichlet distribution. The main grid uses $alpha = 0.5$; the label-skew study adds $alpha = 0.1$ and $alpha = 1.0$. Each split is written once to Parquet shards and read back through DuckDB (Raasveldt and Mühleisen, 2019), so every run with the same seed and $alpha$ sees the same data. One extended study uses CIFAR-10 (Krizhevsky, 2009): 50,000 training and 10,000 test colour images of 32#sym.times\32 pixels in 10 classes, split the same way with $alpha = 0.5$.

We measured the skew from the shards (seeds 0 to 4). A client holds on average #m.skew_a0p1_classes classes with at least 1% of its samples at $alpha = 0.1$, #m.skew_a0p5_classes at $alpha = 0.5$ and #m.skew_a1_classes at $alpha = 1.0$. Its largest class makes up on average #m.skew_a0p1_maxshare%, #m.skew_a0p5_maxshare% and #m.skew_a1_maxshare% of its data. For each class, our partitioner draws how that class is shared across clients. Hsu et al. (2019) instead draw a class mix for each client, so $alpha$ values are not directly comparable across papers. For the hyperparameter check only, 10,000 training images are held out as a validation set before partitioning.

== Models and local training
The main model is a multi-layer perceptron with 784 inputs, 128 ReLU hidden units and 10 outputs (101,770 parameters). The second model is a small CNN: two 5#sym.times\5 convolutions with 8 and 16 channels, each followed by ReLU and 2#sym.times\2 max pooling, then fully connected layers of 64 and 10 units (20,522 parameters). For CIFAR-10 the same layout takes 3 input channels (30,138 parameters) and first normalizes each channel with fixed dataset means and standard deviations; without this step it stayed near chance in a short trial. Local training is one epoch of SGD per round with learning rate $eta = 0.05$, momentum 0.9 and batch size 128. The optimizer is created fresh each round, so momentum does not carry across rounds. In round $t$, client $i$ sends
$ Delta bold(w)_i^((t)) = bold(w)_(i, "local")^((t)) - bold(w)_("global")^((t)). $

== Wire formats
In INT8 mode a client maps its update $bold(x) in RR^D$ to signed 8-bit integers with one scale per vector:
$ s = max_j |x_j|, quad S = s / 127, quad q_j = "clip"("round"(x_j \/ S), -127, 127). $ <eq-int8>
The server reconstructs $hat(x)_j = q_j S$, so the error per element is at most $S \/ 2$. One MLP update shrinks from #m.f32_bytes to #m.int8_bytes bytes (one int8 value per parameter plus a 4-byte scale), a #m.savings% cut. INT4 uses the same scheme with integers in $[-7, 7]$, two per byte. The 1-bit Sign format sends $"mean"(|bold(x)|) dot "sign"(bold(x))$, with zero mapped to $+1$ (Bernstein et al., 2018; Karimireddy et al., 2019). Per client and round the payload is #m.bw_kb_float32 KiB (Float32), #m.bw_kb_int8 KiB (INT8), #m.bw_kb_int4 KiB (INT4) and #m.bw_kb_sign KiB (Sign). We use no error feedback. Attacker updates are encoded in the same format as honest ones, since the server can only decode that format.

== Attacks
A fixed share of clients, $f \/ N in {10%, 20%, 30%}$, is Byzantine. They use one of four attacks.
- *Sign-flip:* $bold(v)_"byz" = -2.5 bold(v)_"honest"$, which pushes the model against the honest direction.
- *Gaussian:* $bold(v)_"byz" tilde cal(N)(0, sigma^2 bold(I))$ with $sigma = 5$.
- *ALIE* (Baruch et al., 2019): every attacker sends $bold(mu) - c z bold(sigma)$, where $bold(mu)$ and $bold(sigma)$ are the coordinate-wise mean and standard deviation of all clients' true updates in that round, $s = floor(N \/ 2 + 1) - f$ and $z = Phi^(-1)((N - s) \/ N)$. The published attack uses $c = 1$.
- *IPM* (Xie et al., 2019): every attacker sends $-epsilon bold(mu)$. Our published-strength runs use $epsilon = 0.1$.
ALIE and IPM attackers see every client's true update. That is the strongest form of these attacks, not the most realistic one. @sec-calib chooses larger $c$ and $epsilon$ by a fixed rule.

== Aggregators
*FedAvg* is the unweighted mean of all updates; @sec-weighted compares it with weighting by sample count. *Multi-Krum* (Blanchard et al., 2017) scores each update by the sum of squared distances to its $N - f - 2$ nearest neighbours and averages the $N - f$ lowest-scoring updates; this needs $2f + 2 < N$. *Coordinate-wise median* takes the median of each coordinate. *Coordinate-wise trimmed mean* drops the $k = ceil(beta N)$ largest and $k$ smallest values of each coordinate, with $beta = f \/ N$, and averages the rest (Yin et al., 2018). Unless stated otherwise, the server is given the true $f$. With $f = 0$, Multi-Krum averages all updates and trimmed mean drops none, so both compute the plain mean; @sec-assumedf runs them with $f > 0$ and no attackers.

== Experiments and seeds
The main grid has #m.grid_runs runs: 4 aggregators #sym.times 2 attacks (sign-flip, Gaussian) #sym.times 3 attacker shares #sym.times 2 precisions (Float32, INT8) #sym.times #m.grid_seeds seeds (#m.grid_seed_range), plus clean runs without attackers. A wrong-f experiment adds #m.wrong_f_runs runs with the same seeds. Twelve further experiments add #m.ext_runs runs. The clean runs at assumed $f > 0$ and weighted FedAvg use seeds 0 to 19; the attacks at chosen strengths and CIFAR-10 use seeds 0 to 9; the Fashion-MNIST CNN and the hyperparameter search use seeds 0 to 2; all others use seeds 0 to 4. All runs last 50 rounds, except the 150-round long-run study and the 30-round CNN study.

One seed sets the data split, the model initialization, which clients are Byzantine, the Gaussian noise and the batch order. All #m.all_runs runs ran on CPU with 2 PyTorch threads and repeat bit for bit at that setting; the thread count is stored with each run. An earlier set of 320 runs at 10 threads could not be reproduced exactly on the same machine, so we reran them at 2 threads and replaced them.

== Statistics <sec-statsmethod>
We compare INT8 with Float32 for the same aggregator, attack and seed. For each setting we report the mean paired difference, a paired $t$ 95% confidence interval and an exact two-sided sign-flip permutation $p$-value. The analysis plan was written into `experiments/config.yaml` on 9 December 2026, before seeds 10 to 19 and five of the extended experiments were run. Its primary test covers the 21 main-grid settings of the three robust aggregators, with Holm's correction over all 21 as one family. With $n = #m.stat_n_seeds$ seeds the smallest possible $p$ is #m.stat_min_p, so the smallest Holm-adjusted $p$ is #m.stat_min_p_holm. We also ask whether the whole confidence interval lies within #sym.plus.minus#m.stat_margin accuracy points.

Two points about timing limit how far this plan protects against choices made after seeing data. We chose the #sym.plus.minus#m.stat_margin margin after seeing seeds 0 to 4, and we wrote the plan after seeing seeds 0 to 9, including the coordinate median result. We therefore also report seeds 10 to 19 on their own. Every other $p$-value in this report is uncorrected and exploratory.

// ---------------------------------------------------------------- 3
= Results: Main Grid <sec-main>

At 30% sign-flip with INT8, FedAvg ends at #m.fa30%, which is chance level for 10 classes. Multi-Krum ends at #m.mk30%, trimmed mean at #m.tm30% and coordinate median at #m.cm30% (@tab-robust). At 20% sign-flip, Multi-Krum ends at #m.mk20_f32% with Float32 and #m.mk20% with INT8, a difference smaller than one standard deviation (#m.mk20_sd). @tab-precision compares the two precisions for every aggregator; uplink drops by #m.savings% in each case.

#figure(table_1_robustness, caption: [Final test accuracy (%) with INT8, mean #sym.plus.minus standard deviation over seeds #m.grid_seed_range.]) <tab-robust>

#figure(table_2_precision, caption: [Float32 versus INT8 at 20% sign-flip: final accuracy and uplink per client and round.]) <tab-precision>

#grid(
  columns: (1fr, 1fr),
  gutter: 0.8em,
  align: bottom,
  [#figure(image("figures/fig1_convergence_20pct_signflip.png", width: 100%), caption: [Test accuracy per round at 20% sign-flip (INT8, #m.grid_seeds seeds; band: #sym.plus.minus 1 std).]) <fig-conv>],
  [#figure(image("figures/fig2_accuracy_vs_attacker_share.png", width: 100%), caption: [Final accuracy against attacker share (sign-flip, INT8, #m.grid_seeds seeds).]) <fig-share>],
)

== Wrong assumed number of attackers
A real server does not know how many clients are malicious. We fixed the true number of attackers at $f = 6$ (30% sign-flip, INT8) and told the server $f_"assumed" in {2, 4, 6, 8}$ (@tab-wrongf). With $f_"assumed" = 2$, Multi-Krum falls to #m.mk_wf2% and trimmed mean to #m.tm_wf2%, because attacker updates reach the average. With $f_"assumed" = 8$, they end at #m.mk_wf8% and #m.tm_wf8%, at the cost of discarding some honest updates. In this setup it is safer to set $f_"assumed"$ at or above the expected number of attackers.

#figure(table_3_wrong_f, caption: [Final accuracy (%) when the server assumes the wrong number of attackers. True $f = 6$ (30% sign-flip, INT8), seeds #m.grid_seed_range.]) <tab-wrongf>

== Multi-Krum rejection rates
Under Gaussian noise, Multi-Krum rejected #m.rej_gauss_min% of attacker updates even in its worst run. Sign-flip is harder: averaged over seeds and both precisions, rejection ranges from #m.rej_sf_min% to #m.rej_sf_max% depending on attacker share (@tab-rej). The honest false-rejection rate shows whether label skew makes honest clients look like attackers.

#figure(table_4_multikrum, caption: [Multi-Krum attacker rejection and honest false-rejection rates, averaged over 50 rounds and over seeds.]) <tab-rej>

== Planned test of the INT8 effect <sec-stats>
Under the planned test, INT8 lowers the accuracy of coordinate median significantly in #m.stat_coordinate_n_sig of #m.stat_coordinate_n settings, with mean differences from #m.stat_coordinate_max_diff to #m.stat_coordinate_min_diff points (@tab-stats). It lowers trimmed mean significantly in #m.stat_trimmed_n_sig of #m.stat_trimmed_n settings: 30% sign-flip and 20% and 30% Gaussian noise. INT8 is below Float32 for trimmed mean in all #m.stat_trimmed_n settings, with differences from #m.stat_trimmed_max_diff to #m.stat_trimmed_min_diff points. Multi-Krum has #m.stat_multikrum_n_sig significant settings, and its mean differences lie between #m.stat_multikrum_min_diff and #m.stat_multikrum_max_diff points.

The effects are small. The 95% confidence interval lies within #sym.plus.minus#m.stat_margin points in #m.stat_n_equiv_robust of #m.stat_n_robust settings. The exception is #m.stat_not_equiv_list, whose interval reaches #m.stat_widest_ci_robust points. FedAvg is not part of the planned family: under attack it varies so much between seeds that its intervals are wide.

On seeds 10 to 19 alone, which nobody had seen when the plan was written, INT8 is lower for coordinate median in #m.late_coordinate_n_neg of #m.late_coordinate_n settings, for trimmed mean in #m.late_trimmed_n_neg of #m.late_trimmed_n and for Multi-Krum in #m.late_multikrum_n_neg of #m.late_multikrum_n. With #m.late_n_seeds seeds and Holm over #m.late_n tests the smallest possible adjusted $p$ is #m.late_min_p_holm, and #m.late_n_sig_holm settings are significant on their own. The direction of the effect holds on new seeds; its significance rests on all #m.stat_n_seeds.

#figure(table_stats, caption: [INT8 minus Float32 accuracy, paired by seed, main grid. $p$: exact permutation test; $p$ (Holm): corrected over the #m.stat_n_robust robust-aggregator settings as one family, as planned; last column: whether the 95% CI lies within #sym.plus.minus#m.stat_margin points.]) <tab-stats>

== Robust rules that expect attackers when there are none <sec-assumedf>
The clean runs above give the server $f = 0$, which turns Multi-Krum and trimmed mean into the plain mean; they differ from FedAvg only in the order in which floating-point numbers are added. To test the rules as they would run when attackers are expected, we told the server $f = 2$, 4 or 6 with no attackers present (@tab-assumedf).

With Float32, discarding updates costs accuracy under label skew. Paired by seed, $f = 6$ changes Multi-Krum by #m.caf_multikrum_cost6 points and trimmed mean by #m.caf_trimmed_cost6 points against $f = 0$. INT8 minus Float32 for Multi-Krum is #m.caf_multikrum_f2_diff, #m.caf_multikrum_f4_diff and #m.caf_multikrum_f6_diff points at $f = 2$, 4 and 6. For trimmed mean it grows with the number of values trimmed: #m.caf_trimmed_f2_diff, #m.caf_trimmed_f4_diff and #m.caf_trimmed_f6_diff points ($p =$ #m.caf_trimmed_f2_p, #m.caf_trimmed_f4_p and #m.caf_trimmed_f6_p, uncorrected). Coordinate median, which keeps only the middle value of each coordinate, has the largest INT8 cost in @tab-stats. One explanation consistent with this ordering, which we have not tested directly, is that rounding changes which value sits at a given rank within a coordinate, and a rule that keeps fewer values per coordinate depends more on those ranks.

#figure(table_assumed_f, caption: [No attackers; the server is told $f$. Final accuracy (%), mean #sym.plus.minus std over #m.caf_seeds seeds. $f = 0$ rows are the clean runs of the main grid. Diff is INT8 minus Float32, paired by seed.]) <tab-assumedf>

== Why INT8 does not hide attackers <sec-mech>
In every attacked run we logged three L2 distances per round: between pairs of honest updates, between honest and attacker updates, and the compression error of each honest update.

For Multi-Krum at 20% sign-flip, the INT8 error of an honest update has norm #m.mech_signflip_int8_err. Two honest updates are #m.mech_signflip_int8_pair apart, and an honest and an attacker update #m.mech_signflip_int8_att (@tab-mech, @fig-mech). The error is #m.mech_signflip_int8_err_ratio times the honest-to-honest distance. The ratio of attacker distance to honest distance is #m.mech_signflip_float32_att_ratio with Float32 and #m.mech_signflip_int8_att_ratio with INT8, so the gap Multi-Krum relies on is unchanged. With 1-bit Sign the error grows to #m.mech_signflip_sign_err_ratio times the honest distance, and the attacker ratio is #m.mech_signflip_sign_att_ratio.

At their published strengths, ALIE and IPM attackers are closer to honest updates than honest updates are to each other (ratios #m.mech_alie_int8_att_ratio and #m.mech_ipm_int8_att_ratio with INT8), with or without compression. These distances describe whole vectors, so they do not explain the coordinate-wise results above.

#figure(table_mechanism, caption: [Mean L2 distances per round, Multi-Krum, 20% attackers, $alpha = 0.5$, MLP. Codec error is the norm of an honest update's compression error.]) <tab-mech>

#figure(image("figures/fig3_mechanism_distances.png", width: 70%), caption: [Distances between updates with INT8 (log scale), Multi-Krum, 20% attackers.]) <fig-mech>

// ---------------------------------------------------------------- 4
= Results: Extended Studies <sec-ext>

== ALIE and IPM at their published strengths
Multi-Krum rejected #m.sa_alie30_multikrum_rej% of ALIE updates and #m.sa_ipm30_multikrum_rej% of IPM updates at 30%, and @tab-strong shows the same at every share. These attacks also do little damage here: even undefended FedAvg ends between #m.sa_ipm30_fedavg_int8% (30% IPM) and #m.sa_alie10_fedavg_int8% (10% ALIE) with INT8. Under 30% IPM, Multi-Krum ends at #m.sa_ipm30_multikrum_int8%, below FedAvg. Multi-Krum averages $N - f$ updates; since it kept every attacker update, the updates it dropped were honest, so attackers made up a larger share of its average than of FedAvg's.

With five seeds, no single row can reach $p < 0.05$. Coordinate median has INT8 below Float32 in #m.sa_coordinate_rows_neg of #m.sa_coordinate_rows rows, and in #m.sa_coordinate_n_neg of #m.sa_coordinate_n_pairs seed pairs (#m.sa_coordinate_n_tie equal), the same direction as in the main grid. INT8 is lower in #m.sa_multikrum_n_neg of #m.sa_multikrum_n_pairs pairs for Multi-Krum and #m.sa_trimmed_n_neg of #m.sa_trimmed_n_pairs for trimmed mean.

#figure(table_strong, caption: [ALIE ($c = 1$) and IPM ($epsilon = 0.1$): final accuracy (%), mean #sym.plus.minus std over seeds 0 to 4. Diff is INT8 minus Float32, paired by seed.]) <tab-strong>

== Choosing stronger ALIE and IPM <sec-calib>
Attacks that barely hurt FedAvg cannot show whether a defence helps. Before running them, we fixed a rule in `experiments/config.yaml`: for each attack and attacker share, take the smallest strength that lowers mean FedAvg Float32 accuracy over seeds 0 to 4 by at least 10 points against clean FedAvg on the same seeds (#m.cal_clean%); if none does, take the largest. We tried $c in {1, 2, 4, 8}$ for ALIE and $epsilon in {0.1, 0.5, 1, 2, 4, 8}$ for IPM (@tab-calib). The rule chose $c = #m.cal_alie30_strength$ for 30% ALIE, $epsilon = #m.cal_ipm20_strength$ for 20% IPM and $epsilon = #m.cal_ipm30_strength$ for 30% IPM. At 20% ALIE no strength met the rule; even $c = #m.cal_alie20_strength$ left FedAvg at #m.cal_alie20_acc%, so that setting stays a weak attack.

#figure(table_calibration, caption: [FedAvg, Float32: final accuracy (%) at each attack strength, mean over seeds 0 to 4. "Minus clean" is against clean FedAvg on the same seeds.]) <tab-calib>

== ALIE and IPM at the chosen strengths
At the chosen strengths the defences matter (@tab-calibrated, Float32, #m.ca_seeds seeds). At 30% ALIE FedAvg ends at #m.ca_alie30_fedavg_f32%, while Multi-Krum rejects #m.ca_alie30_multikrum_rej% of attacker updates and ends at #m.ca_alie30_multikrum_f32%: scaled by $c = #m.cal_alie30_strength$, the ALIE update is no longer close to the honest ones. At 20% IPM FedAvg ends at #m.ca_ipm20_fedavg_f32%; Multi-Krum rejects #m.ca_ipm20_multikrum_rej% of attacker updates and ends at #m.ca_ipm20_multikrum_f32%, coordinate median at #m.ca_ipm20_coordinate_f32% and trimmed mean at #m.ca_ipm20_trimmed_f32%. At 30% IPM all aggregators lose more: FedAvg ends at #m.ca_ipm30_fedavg_f32%, Multi-Krum at #m.ca_ipm30_multikrum_f32% with #m.ca_ipm30_multikrum_rej% rejection, coordinate median at #m.ca_ipm30_coordinate_f32% and trimmed mean at #m.ca_ipm30_trimmed_f32%.

INT8 does not help these attackers past Multi-Krum: its rejection rates and accuracy are close for both formats. For coordinate median, INT8 minus Float32 is #m.ca_alie20_coordinate_diff, #m.ca_alie30_coordinate_diff, #m.ca_ipm20_coordinate_diff and #m.ca_ipm30_coordinate_diff points under the #m.ca_cm_n attacks, the same direction as in the main grid.

#figure(table_calibrated, caption: [ALIE and IPM at the strengths chosen in @sec-calib: final accuracy (%), mean #sym.plus.minus std over #m.ca_seeds seeds. Diff is INT8 minus Float32, paired by seed; $p$ is uncorrected.]) <tab-calibrated>

== FedAvg weighted by sample count <sec-weighted>
Our FedAvg baseline is the unweighted mean. McMahan et al. (2017) weight each update by its client's number of samples. With weighting, clean FedAvg ends #m.wf_none_diff points higher, at #m.wf_none_w% against #m.wf_none_u% ($p$ #m.wf_none_p, Float32). Weighting gives no protection against attackers: at 30% sign-flip it ends at #m.wf_signflip30_w%, and under attack the paired differences from unweighted FedAvg vary widely between seeds (@tab-weighted). The robust aggregators do not weight by sample count in either case, so this choice affects only the FedAvg baseline.

#figure(table_weighted, caption: [FedAvg, Float32: unweighted against weighted by sample count, mean #sym.plus.minus std over #m.wf_seeds seeds. Diff is weighted minus unweighted, paired by seed.]) <tab-weighted>

== Label skew
In clean runs, stronger skew lowers accuracy for every aggregator. FedAvg with INT8 ends at #m.al_fedavg_none_a0p1% at $alpha = 0.1$, #m.al_fedavg_none_a0p5% at 0.5 and #m.al_fedavg_none_a1% at 1.0. Coordinate median is hit hardest, at #m.al_coordinate_none_a0p1% in clean runs at $alpha = 0.1$ (@tab-alpha).

At $alpha = 0.1$ INT8 also costs coordinate median more. INT8 minus Float32 is #m.al_coordinate_none_a0p1_diff points in clean runs, #m.al_coordinate_signflip_a0p1_diff under sign-flip and #m.al_coordinate_alie_a0p1_diff under ALIE. In each case INT8 was lower on every seed ($p =$ #m.al_coordinate_none_a0p1_p with #m.al_coordinate_none_a0p1_n seeds, the smallest $p$ possible). Multi-Krum under sign-flip at $alpha = 0.1$ shows #m.al_multikrum_signflip_a0p1_diff with $p =$ #m.al_multikrum_signflip_a0p1_p, which is not evidence of a difference.

#figure(table_alpha, caption: [Final INT8 accuracy (%) and INT8 minus Float32 by Dirichlet $alpha$, seeds 0 to 4.]) <tab-alpha>

== Fewer bits: INT4 and 1-bit sign
For Multi-Krum, Float32 and INT8 end close together, and accuracy falls further with INT4 and again with Sign. At 20% sign-flip Multi-Krum ends at #m.bw_multikrum_signflip_float32% (Float32), #m.bw_multikrum_signflip_int8% (INT8), #m.bw_multikrum_signflip_int4% (INT4) and #m.bw_multikrum_signflip_sign% (Sign) (@tab-bits, @fig-bits).

Coordinate median does not follow this order, and neither does trimmed mean under attack. Trimmed mean at 20% sign-flip ends at #m.bw_trimmed_signflip_int4% with INT4 and #m.bw_trimmed_signflip_sign% with Sign. Coordinate median with INT4 falls to #m.bw_coordinate_none_int4% in clean runs and #m.bw_coordinate_signflip_int4% under sign-flip, while 1-bit Sign keeps #m.bw_coordinate_none_sign% and #m.bw_coordinate_signflip_sign%. A possible cause, which we have not tested, is that 4-bit rounding sets many small coordinates to zero, so the coordinate-wise median of many clients is often zero. None of these formats uses error feedback, which the compression literature uses to recover accuracy (Karimireddy et al., 2019).

#figure(table_bits, caption: [Final accuracy (%) by wire format, mean #sym.plus.minus std over seeds 0 to 4. Payload per client and round in the header.]) <tab-bits>

#figure(image("figures/fig4_bit_width.png", width: 100%), caption: [Final accuracy by wire format and payload size.]) <fig-bits>

== A second model
The CNN, with #m.cnn_seeds seeds and #m.cnn_rounds rounds, shows the same pattern as the MLP (@tab-cnn). At 20% sign-flip Multi-Krum ends at #m.cnn_multikrum_signflip_f32% with Float32 and #m.cnn_multikrum_signflip_int8% with INT8. Among the robust aggregators, coordinate median shows the largest INT8 gap, #m.cnn_coordinate_signflip_f32% with Float32 against #m.cnn_coordinate_signflip_int8% with INT8. With three seeds we report no significance tests for the CNN. On our CPU a CNN round took #m.cnn_cost_ratio times as long as an MLP round at the same thread count.

#figure(table_cnn, caption: [Small CNN: final accuracy (%), mean #sym.plus.minus std over #m.cnn_seeds seeds, #m.cnn_rounds rounds.]) <tab-cnn>

== A second dataset: CIFAR-10
CIFAR-10 is harder for a model this small: after #m.cifar_rounds rounds clean FedAvg reaches #m.cifar_fedavg_none_f32% with Float32 and #m.cifar_fedavg_none_int8% with INT8 (@tab-cifar). FedAvg under 20% sign-flip falls to #m.cifar_fedavg_signflip_f32%. The robust aggregators keep the model training, and Multi-Krum stays closest to the clean result, at #m.cifar_multikrum_signflip_f32% with Float32 and #m.cifar_multikrum_signflip_int8% with INT8. INT8 cuts the payload from #m.cifar_kb_f32 KiB to #m.cifar_kb_int8 KiB per client and round.

These tests are exploratory and not part of the planned family. With #m.cifar_seeds seeds the smallest possible $p$ is #m.cifar_min_p. For the robust aggregators, INT8 minus Float32 is negative in #m.cifar_n_neg of #m.cifar_n_robust settings; #m.cifar_n_sig_raw have $p < 0.05$ before correction and #m.cifar_n_sig_holm after Holm over the #m.cifar_n_robust. Coordinate median shows the largest differences: #m.cifar_coordinate_none_diff points in clean runs ($p =$ #m.cifar_coordinate_none_p) and #m.cifar_coordinate_signflip_diff under sign-flip ($p =$ #m.cifar_coordinate_signflip_p). Multi-Krum's differences are #m.cifar_multikrum_none_diff, #m.cifar_multikrum_signflip_diff and #m.cifar_multikrum_alie_diff points. The direction matches Fashion-MNIST, and the coordinate median losses are larger. A CIFAR-10 round took #m.cifar_cost_ratio times as long as a Fashion-MNIST CNN round.

#figure(table_cifar, caption: [CIFAR-10, 30,138-parameter CNN: final test accuracy (%), mean #sym.plus.minus std over #m.cifar_seeds seeds (#m.cifar_seed_range), #m.cifar_rounds rounds. Diff is INT8 minus Float32, paired by seed; $p$ is uncorrected.]) <tab-cifar>

== Longer training
Accuracy keeps rising after round 50: from round 50 to round 150 it gains between #m.long_gain_min and #m.long_gain_max points in every setting (@tab-long). At round 150 under 20% sign-flip, INT8 minus Float32 is #m.long_diff_multikrum points for Multi-Krum, #m.long_diff_trimmed for trimmed mean and #m.long_diff_coordinate for coordinate median. The 50-round results therefore describe models that have not finished training. As a convergence check we also report the gain over the last 50 rounds, from round 100 to 150: #m.long_late_min to #m.long_late_max points. Training is slowing but has not stopped.

#figure(table_long, caption: [Mean test accuracy (%) at rounds 50, 100 and 150, seeds 0 to 4.]) <tab-long>

== Hyperparameter check
On the validation split, our fixed setting (learning rate 0.05, momentum 0.9, batch 128) ranks #m.tune_default_rank of #m.tune_n_configs for clean FedAvg with Float32 (@tab-tune). It is #m.tune_gap points below the best setting, #m.tune_best, at #m.tune_best_acc% (#m.tune_seeds seeds). A batch of 64 means twice as many local steps per round. We did not tune for each aggregator or attack.

#figure(table_tuning, caption: [Validation accuracy (%) of #m.tune_n_configs settings, clean FedAvg, Float32, mean #sym.plus.minus std over #m.tune_seeds seeds.]) <tab-tune>

== Rerun at the best validation setting
We reran clean, 20% sign-flip and 20% ALIE runs for all four aggregators at #m.tuned_setting, with #m.tuned_seeds seeds (@tab-tuned). Test accuracy with Float32 rises by #m.tuned_gain_min to #m.tuned_gain_max points over the batch 128 runs in every setting except FedAvg under sign-flip, which stays unstable across seeds. The largest INT8 minus Float32 difference for a robust aggregator is #m.tuned_max_abs_robust points (#m.tuned_max_abs_case, $p = $ #m.tuned_coordinate_signflip_p). Coordinate median is again lower with INT8 in #m.tuned_coord_n_neg of #m.tuned_coord_n settings, as in the main grid. The conclusions therefore do not depend on the slightly weaker fixed setting.

#figure(table_tuned, caption: [Rerun at the best validation setting, MLP, $alpha = 0.5$, seeds 0 to 4. Batch 128 columns are means of the matching main-grid and ALIE runs. Diff is INT8 minus Float32 at the new setting, paired by seed; $p$ is the exact permutation p-value.]) <tab-tuned>

// ---------------------------------------------------------------- 5
= Related Work <sec-related>

Multi-Krum comes from Blanchard et al. (2017); coordinate-wise median and trimmed mean from Yin et al. (2018). Karimireddy, He and Jaggi (2022) show that robust aggregators can fail under heterogeneous data even without attackers. ALIE (Baruch et al., 2019) and IPM (Xie et al., 2019) are attacks designed to pass such defences. On compression, QSGD (Alistarh et al., 2017) and signSGD with majority vote (Bernstein et al., 2019) reduce communication, and error feedback (Karimireddy et al., 2019) recovers accuracy for biased compressors. Ghosh et al. (2021), Zhu and Ling (2023), Gorbunov et al. (2023) and Rammal et al. (2023) combine compression with Byzantine robustness and prove rates for new algorithms. Allouah et al. (2023) add a nearest-neighbour mixing step before robust aggregation to handle heterogeneous data, and Blades (Li et al., 2022) evaluates many attacks and defences, including ALIE and IPM, in one framework.

Closest to our question, Pandu et al. (2026) quantize uplink updates with stochastic rounding, down to 2 bits, for intrusion-detection data, and evaluate coordinate median, trimmed mean and a distance filter under attack. They report that client-scaled quantization changes the attack impact by at most 2.9 points against 32-bit updates, over 3 seeds, and that most of the protection they observe comes from a server-set clipping range. Our study differs in data (images), rounding (deterministic), aggregators (Multi-Krum included) and statistics (#m.grid_seeds paired seeds with a planned test). The INT8 costs we detect, at most #m.stat_max_abs_robust points, are below the resolution of their comparison, so the two results do not conflict.

We propose no method. We measure whether plain uniform quantization changes three standard robust aggregators under a fixed seed protocol, and we log the distances that explain part of the result.

// ---------------------------------------------------------------- 6
= Limitations

+ *Simulation only.* All clients run in one process on one CPU (Intel Core i7-13620H). We measure payload sizes, not transfer time, energy or behaviour on phones or embedded boards, and we do not model network delay or packet loss.
+ *Two small datasets, small models.* The main grid uses Fashion-MNIST and a 101,770-parameter MLP. The CNN studies have fewer seeds, and the CIFAR-10 study is exploratory. Larger networks or other datasets may behave differently.
+ *Seeds.* The main grid, the wrong-f experiment, the clean runs at assumed $f > 0$ and weighted FedAvg use 20 seeds; the attacks at chosen strengths and CIFAR-10 use 10; most other extended studies use 5, and the Fashion-MNIST CNN 3.
+ *Timing of the analysis plan.* The equivalence margin was chosen after seeing seeds 0 to 4, and the plan was written after seeing seeds 0 to 9. Seeds 10 to 19 are the only data nobody had seen; on their own they show the same direction but are too few for significance after correction.
+ *The server knows $f$.* Outside the wrong-f experiment, the aggregator is given the true number of attackers, which is the best case for the defences.
+ *Omniscient strong attacks.* ALIE and IPM attackers see every client's true update. Their strengths were chosen against FedAvg only, so they are not the strongest attacks against each defence.
+ *Hyperparameters.* They were fixed before the study and checked only for clean FedAvg. The rerun at the best setting covers 3 scenarios and 2 wire formats, not the full grid.
+ *No error feedback, no differential privacy.* INT4 and Sign run without error feedback. We add no clipping or privacy noise, which could interact with the rounding error.
+ *50 rounds.* Accuracy is still rising at round 50, and still rising slowly at round 150.

// ---------------------------------------------------------------- 7
= Conclusion

In this simulation, INT8 quantization of client updates cut the upload by #m.savings% and left Multi-Krum's accuracy and attacker rejection unchanged within what #m.grid_seeds paired seeds can detect. It cost the two coordinate-wise rules a small but consistent amount: significant in #m.stat_coordinate_n_sig of #m.stat_coordinate_n settings for coordinate median and #m.stat_trimmed_n_sig of #m.stat_trimmed_n for trimmed mean, at most #m.stat_max_abs_robust points. Without attackers, the cost to trimmed mean grew with the number of values trimmed. The cost was larger under strong label skew and on CIFAR-10, and much larger with INT4. The INT8 error is small next to the distances Multi-Krum relies on, which explains why distance-based attackers stay visible to it. ALIE and IPM at their published strengths did little damage here; at stronger settings Multi-Krum rejected every ALIE update but only part of the IPM updates. The open question this study raises is why coordinate-wise rules are more sensitive to rounding than distance-based selection; we have measured the pattern, not its cause.

// ---------------------------------------------------------------- references
#v(0.4cm)
#heading(numbering: none)[References]
#set par(first-line-indent: 0em, hanging-indent: 1.2em, spacing: 0.6em)
#set text(size: 9pt)

Alistarh, D., Grubic, D., Li, J., Tomioka, R., & Vojnovic, M. (2017). QSGD: Communication-efficient SGD via gradient quantization and encoding. _NIPS 2017_, 1709--1720.

Allouah, Y., Farhadkhani, S., Guerraoui, R., Gupta, N., Pinot, R., & Stephan, J. (2023). Fixing by mixing: A recipe for optimal Byzantine ML under heterogeneity. _AISTATS 2023_, PMLR 206:1232--1300.

Baruch, M., Baruch, G., & Goldberg, Y. (2019). A little is enough: Circumventing defenses for distributed learning. _NeurIPS 2019_.

Bernstein, J., Wang, Y.-X., Azizzadenesheli, K., & Anandkumar, A. (2018). signSGD: Compressed optimisation for non-convex problems. _ICML 2018_, 560--569.

Bernstein, J., Zhao, J., Azizzadenesheli, K., & Anandkumar, A. (2019). signSGD with majority vote is communication efficient and fault tolerant. _ICLR 2019_.

Blanchard, P., El Mhamdi, E. M., Guerraoui, R., & Stainer, J. (2017). Machine learning with adversaries: Byzantine tolerant gradient descent. _NeurIPS 2017_.

Ghosh, A., Maity, R. K., Kadhe, S., Mazumdar, A., & Ramchandran, K. (2021). Communication-efficient and Byzantine-robust distributed learning with error feedback. _IEEE Journal on Selected Areas in Information Theory_, 2(3).

Gorbunov, E., Horváth, S., Richtárik, P., & Gidel, G. (2023). Variance reduction is an antidote to Byzantines: Better rates, weaker assumptions and communication compression as a cherry on the top. _ICLR 2023_.

Hsu, T.-M. H., Qi, H., & Brown, M. (2019). Measuring the effects of non-identical data distribution for federated visual classification. _arXiv:1909.06335_.

Karimireddy, S. P., He, L., & Jaggi, M. (2022). Byzantine-robust learning on heterogeneous datasets via bucketing. _ICLR 2022_.

Karimireddy, S. P., Rebjock, Q., Stich, S. U., & Jaggi, M. (2019). Error feedback fixes SignSGD and other gradient compression schemes. _ICML 2019_.

Konečný, J., McMahan, H. B., Yu, F. X., Richtárik, P., Suresh, A. T., & Bacon, D. (2016). Federated learning: Strategies for improving communication efficiency. _arXiv:1610.05492_.

Krizhevsky, A. (2009). Learning multiple layers of features from tiny images. Technical report, University of Toronto.

Li, S., Ngai, E., Ye, F., Ju, L., Zhang, T., & Voigt, T. (2022). Blades: A unified benchmark suite for Byzantine attacks and defenses in federated learning. _arXiv:2206.05359_.

McMahan, B., Moore, E., Ramage, D., Hampson, S., & Agüera y Arcas, B. (2017). Communication-efficient learning of deep networks from decentralized data. _AISTATS 2017_, 1273--1282.

Pandu, R., Munirathnam, L., Muralidhar, M., Raghunath Kumar Babu, D., Ilagure, Z., & Yogarayan, S. (2026). Quantization-aware federated learning for resource-constrained IoT intrusion detection: Accuracy, communication and robustness trade-offs. _Future Internet_, 18(11), 638. DOI 10.3390/fi18110638.

Raasveldt, M., & Mühleisen, H. (2019). DuckDB: An embeddable analytical database. _SIGMOD 2019_, 1981--1984.

Rammal, A., Gruntkowska, K., Fedin, N., Gorbunov, E., & Richtárik, P. (2023). Communication compression for Byzantine robust learning: New efficient algorithms and improved rates. _arXiv:2310.09804_.

Xiao, H., Rasul, K., & Vollgraf, R. (2017). Fashion-MNIST: A novel image dataset for benchmarking machine learning algorithms. _arXiv:1708.07747_.

Xie, C., Koyejo, O., & Gupta, I. (2019). Fall of empires: Breaking Byzantine-tolerant SGD by inner product manipulation. _UAI 2019_, PMLR 115:261--270.

Yin, D., Chen, Y., Kannan, R., & Bartlett, P. (2018). Byzantine-robust distributed learning: Towards optimal statistical rates. _ICML 2018_, PMLR 80:5650--5659.

Zhu, H., & Ling, Q. (2023). Byzantine-robust distributed learning with compression. _IEEE Transactions on Signal and Information Processing over Networks_. DOI 10.1109/TSIPN.2023.3265892.

// ---------------------------------------------------------------- appendix
#pagebreak()
#set par(first-line-indent: 0em, hanging-indent: 0em)
#set text(size: 10pt)
#counter(heading).update(0)
#set heading(numbering: "A.1")
= Reproduction

Every table, figure and number in this report is generated from `results/results.duckdb` by `experiments/make_report_assets.py`. Code and data: #link("https://github.com/Rajchhapariya/edgefed-bench")[github.com/Rajchhapariya/edgefed-bench].

```bash
pip install -r requirements.txt
python -m unittest discover tests -v
python experiments/run_grid.py --experiment everything --threads 2
python experiments/partition_stats.py
python experiments/make_report_assets.py
typst compile report/edgefed_bench_v2.typ report/edgefed_bench_v2.pdf
```

The runner resumes where it stopped and can be split across processes with `--shard k/K`; see the README, Section 7.3. Hardware and software versions are in `results/ENVIRONMENT.md`.
