# Stanford Stages

Automated sleep staging scoring and narcolepsy screening.

This independent modernization of the [original Stanford Stages repository](https://github.com/Stanford-STAGES/stanford-stages/tree/manuscript) ports the published inference pipeline to TensorFlow 2 and adds batch processing. The original model architecture, trained parameters, preprocessing and feature extraction form the basis of this implementation. Please cite Stephansen et al. (2018), as described below.

## Modern TensorFlow inference

The published 16-model inference ensemble runs on TensorFlow 2.18.1 and
Keras, with Apple Silicon GPU acceleration through `tensorflow-metal`.
The supported Python version is 3.12, the newest version with official Apple
Metal wheels for this TensorFlow stack. CPU inference is also supported.

From the repository root, create the environment and install dependencies:

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Download or copy the original `ml/ac` and `ml/gp` directories as described below.
Model archives and converted inference weights are distributed separately from this repository.
Convert all 16 network checkpoints and 80 Gaussian-process folds once:

```sh
.venv/bin/python convert_weights.py
```

The converted files are written under `ml/modern/`. They contain the inference
parameters as NumPy arrays, including the batch normalization moving statistics,
reordered Keras LSTM gates and original forget bias, and GPflow variational
parameters. The application loads these files automatically. It can also read
and convert the original checkpoint files at runtime. The GP prediction uses
float64 SciPy linear algebra on the CPU to preserve the original GP equations.

Run the example patient using:

```sh
sh verify_chp_040.sh /path/to/CHP040.edf
```

The existing JSON command-line arguments and output filenames are supported.
The script defaults to `CHP040.edf` in the current directory and uses the new
virtual environment. Use a copy of the EDF and its preprocessing cache when
comparing with a legacy run because outputs are saved alongside the input EDF.
For a fresh staging run, ensure there is no existing hypnodensity cache.

### Process a directory of EDFs

Create a JSON channel mapping, starting from `channels.example.json`. Channel
values can be zero-based EDF channel indices or exact EDF signal labels.
For example, when the recordings use these labels:

```json
{
  "centrals": ["C3-A2", "C4-A1"],
  "occipitals": ["O1-A2", "O2-A1"],
  "eog_l": "EOG-L",
  "eog_r": "EOG-R",
  "chin_emg": "Chin EMG"
}
```

A single central or occipital channel can be specified with `central` or
`occipital`. Both EOG channels and one chin EMG channel are required.
The [AASM example](channels.aasm.json) uses common Nox EDF labels for conventional PSG.
The [SAS example](channels.sas.json) uses frontal EEG substitutions and temporalis EMG.
The SAS mapping is experimental and has not been validated for narcolepsy screening. The mapping is resolved against each EDF independently, so label
mappings also support recordings with different channel ordering.

```sh
.venv/bin/python batch_process.py /path/to/edfs /path/to/output --channels channels.json
```

The script processes `.edf` and `.EDF` files in the input directory in sequence.
Each successful recording gets its own directory named after its filename stem,
with the diagnosis, hypnogram, hypnodensity text and plot, caches, resolved
channel mapping (`run.json`), and processing log. The source EDF is accessed via
a temporary symlink, so no input recording is copied or modified.

After processing, `output/summary.csv` contains the columns `filename`, `score`,
and `diagnosis`, including diagnoses from previously completed output folders.
A matching completed recording is skipped on subsequent runs. If an existing
recording's input or mapping changed, use a different output directory or move
its old result directory before retrying. Failed recordings are reported at the
end and their logs remain in hidden temporary directories in the output folder.

The original preprocessing, feature extraction, ensemble scaling, and 1000-epoch
recurrent state reset are preserved. The convolution kernels have depth one,
so the port uses equivalent 2D convolutions on independent epochs in bounded
batches, allowing Metal acceleration without changing the recurrent sequence.

Validate numerical conversion against the original checkpoint operations:

```sh
.venv/bin/python compare_checkpoint.py
```

The converted networks were verified against the original 3D convolution and
BasicLSTMCell equations on deterministic test data. The CHP040 public example
was also processed from its raw EDF and from a legacy preprocessing cache.

| Validation | Result |
| --- | --- |
| Original published CHP040 score | 0.1658 |
| Modern pipeline score (fresh EDF, all 16 models) | 0.1658 |
| Maximum absolute logit difference for converted networks | 5.25 × 10⁻⁶ |
| Hypnogram agreement (fresh EDF vs. legacy preprocessing cache) | 2,143 / 2,143 epochs |

These are software equivalence checks for the published example and original
checkpoint equations. Clinical performance on new recordings and alternative
montages requires independent validation. Keep patient recordings, generated
results, and their caches outside version control.

# Initial configuration

## Models

Classification models are hosted externally and should be downloaded and extracted into the repositories 'ml/' subfolder

* ac.zip - www.informaton.org/narco/ml/ac.zip [770 MiB, 807 MB]
* gp.zip - www.informaton.org/narco/ml/gp.zip ([Mirror 2](https://stanfordmedicine.box.com/shared/static/de1741vdu2x0ltodpnsqftr533vwmkvb.zip)) [61.4 MiB, 64.4 MB] 

When complete the 'ml/' directory tree should like:<pre>
ac/
gp/
noiseM.mat
scaling</pre>

## Validation

The sleep study CHP_040.edf is may be used to verify your setup.  It can be downloaded from the following mirrors:

1. [Mirror 1](https://stanfordmedicine.box.com/shared/static/0lvvyaprzinzz7dult87t7hr96s2dnqq.edf) [380 MB]
2. [Mirror 2](https://www.informaton.org/narco/ml/validation/CHP040.edf) [380 MB]

Pass the EDF path directly to the verification script:

```sh
sh verify_chp_040.sh /path/to/CHP040.edf
```

### Using one model (quick check)

This validation tests your configuration using one model, 'ac_rh_ls_lstm_01' and is recommended as
a first step to making sure the application is configured correctly simply because it takes
less time to check than running all 16 models.  

1. Edit the inf_config.py file so that the model_used property is set as follows:

<pre><code>self.models_used = ['ac_rh_ls_lstm_01']</code></pre>

2. Run the shell script from a command line terminal as:

<pre><code>sh ./verify_chp_040.sh</code></pre>

3. Check results

Upon successful completion, a hypnogram file and hypnodensity image will be created
and saved in the same directory as the input CHP040.edf file.  

Expected results for the ac_rh_ls_lstm_01 hypnogram and hypnodensity results can be found here:

* [Hypnogram (single model)](https://www.informaton.org/narco/ml/validation/ac_rh_ls_lstm_01/CHP040.hypnogram.txt) [4 KB]

* [Hypnodensity image (single model)](https://www.informaton.org/narco/ml/validation/ac_rh_ls_lstm_01/CHP040.hypnodensity.png) [158 KB]

Expected diagnosis output is:

<pre>Score: -0.0076
Diagnosis: Narcolepsy type 1</pre>


### Using all models

This validation tests your configuration using all 16 models and is the recommended way
for running the application.  

1. Edit the inf_config.py file and ensure that model_used property is set as follows:

<pre><code>self.models_used = ['ac_rh_ls_lstm_01', 'ac_rh_ls_lstm_02',
                    'ac_rh_ls_lstm_03', 'ac_rh_ls_lstm_04',
                    'ac_rh_ls_lstm_05', 'ac_rh_ls_lstm_06',
                    'ac_rh_ls_lstm_07', 'ac_rh_ls_lstm_08',
                    'ac_rh_ls_lstm_09', 'ac_rh_ls_lstm_10',
                    'ac_rh_ls_lstm_11', 'ac_rh_ls_lstm_12',
                    'ac_rh_ls_lstm_13', 'ac_rh_ls_lstm_14',
                    'ac_rh_ls_lstm_15', 'ac_rh_ls_lstm_16']</code></pre>

2. Run the shell script from a command line terminal as:

<pre><code>sh ./verify_chp_040.sh</code></pre>

Note: If the shell script has been run before using a single model, you will need to delete the previously cached "pickle" files.  Edit the verify_chp_040.sh script and uncomment the line:

<pre><code># rm /Users/unknown/data/sleep/narcoTest/CHP040.\*pkl</code></pre>
to remove any previously saved pickle files.

3. Check results

Upon successful completion, a hypnogram file and hypnodensity image will be created
and saved in the same directory as the input CHP040.edf file.  

Expected results for may be found here:

* [Hypnogram (full)](https://www.informaton.org/narco/ml/validation/all/CHP040.hypnogram.txt) [4 KB]

* [Hypnodensity image (full)](https://www.informaton.org/narco/ml/validation/all/CHP040.hypnodensity.png) [155 KB]

Expected diagnosis output is:

<pre>Score: 0.1658
Diagnosis: Narcolepsy type 1</pre>

## Output

### Narcolepsy diagnosis

The algorithm produces values between −1 and 1, with 1 indicating a high probability of narcolepsy. The cut-off threshold between narcolepsy type 1 and “other“ is set at −0.03.  See [Neural network analysis of sleep stages enables efficient diagnosis of narcolepsy](https://www.nature.com/articles/s41467-018-07229-3) for details.  

### Hypnogram

The hypnogram provides a numeric indicator of wake or sleep stage for every epoch scored.  
By default, epochs are scored in 15 s intervals as follows:

* Wake: `0`
* Stage 1 sleep: `1`
* Stage 2 sleep: `2`
* Stage 3/4 sleep: `3`
* Rapid eye movement (REM) sleep: `5`

### Hypnodensity

#### Text
The hypnodensity text output is the same length (number of epochs/rows) as the hypnogram.  Instead of a
sleep score, however, five probabilities are given representing the likelihood of the
sleep stage corresponding to its column for the current epoch.  Probabilities are ordered
starting with wake, and moving to deeper stages of sleep, with REM sleep last.

For example:

<pre>0.24 0.01 0.02 0.03 0.70</pre>

Represents

* Wake: 24% likelihood
* Stage 1 sleep: 1% likelihood
* Stage 2 sleep: 2% likelihood
* Stage 3/4 sleep: 3% likelihood
* REM sleep: 70% likelihood

#### Image

The x-axis of the hypnodensity plot represents the epochs from the beginning to the
end of the study, which are measured in 15 s intervals by default.  The y-axis ranges from
0 to 1 and represents the hypnodensity - the probability of each sleep stage and wake.  
Different colors are used to represent wake and each sleep stage.  For each epoch, the probability of wake is drawn first as a vertical line to the proportion of the y-axis range it represents.
Stage 1 is then stacked on top of this, followed by Stages 2, 3/4, and REM sleep such that the
entire spectrum is covered.  Color matching is as follows:

* Wake: white
* Stage 1 sleep: pink
* Stage 2 sleep: aqua/turquoise
* Stage 3/4 sleep: blue
* REM sleep: green

## Input

### JSON arguments

Javascript object notation (json) is used for passing parameters to the application.  

Three parameters that can be adjusted include setting the channel indices for input,
and what output should be printed to the screen and/or saved to disk.  
The keys for these parameters, and their corresponding definitions are as follows:

* `channel_indices`
   * Description
    Assigns channel indices corresponding to the central, occipital, ocular, and chin EMG. One or two EEG channels may be assigned
to the central and occipital categories.  Both left and right EOG channels are required for the corresponding occular category, and one channel is required for the chin EMG.  In the event that two channels are presented for an EEG category (central or occipital), a quality metric is calculated
for each channel, and the optimal channel is selected for use.  Channel indices are 0 based and correspond to the channel labels list provided in
the .EDF file header.
   * Supported keys and values  
       * `central`: C3 or C4 channel index
       * `central3`: C3 channel index
       * `central4`:  C4 channel index
       * `centrals`: [C3 channel index, C4 channel index]
       * `occipital`: O1 or O2 channel index
       * `occipital1`: O1 channel index
       * `occipital2`: O2 channel index
       * `occipitals`: [O1 channel index, O2 channel index]
       * `eog_l`: Left EOG channel index
       * `eog_r`: Right EOG channel index
       * `eogs`: [Left EOG channel index, Right EOG channel index]
       * `chin_emg`: EMG channel index
* `show`
   * Description
    Flags for determining which results are output to the console.
   * Supported keys: allowed and [default] values
      * `plot`: true or [false]
      * `hypnodensity`: true or [false]
      * `hypnogram`: true or [false]
      * `diagnosis`: [true] or false

* `save`
   * Description
    Flags for determining which results are saved to disk.  Files are saved to the same directory
    as the input .edf file.  Save filenames are generated by pairing the .edf file's basename with
    the file extension matching the output type requested.
   * Supported keys: allowed and [default] values (file extension used by default when true)
      * `plot`: [true] or false  (.hypnodensity.png)
      * `hypnodensity`: [true] or false (.hypnodensity.txt)
      * `hypnogram`: [true] or false (.hypnogram.txt)
      * `diagnosis`: [true] or false (.diagnosis.txt)

* `filename`
   * Description
    Alternative filename to use in place of the default naming convention and path location used when saving results.  
   * Supported keys
      * `plot`: Full path for hypnodensity image file
      * `hypnodensity`: Full path for hypnodensity output text file
      * `hypnogram`: Full path for hypnogram output text file
      * `diagnosis`: Full path for diagnosis output text file

## Licensing and Attribution

This software retains the original Creative Commons Attribution 4.0 International license ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); see [LICENSE](LICENSE)). The original project and authors are credited below. This fork includes changes for TensorFlow 2/Keras inference, checkpoint conversion, Apple Metal acceleration, modern dependencies, and batch processing.

Include the following citation when attributing use of this software:

Jens B. Stephansen, Alexander N. Olesen, Mads Olsen, Aditya Ambati, Eileen B. Leary, Hyatt E. Moore, Oscar Carrillo et al. ["Neural network analysis of sleep stages enables efficient diagnosis of narcolepsy."](https://www.nature.com/articles/s41467-018-07229-3). Nature Communications 9, Article number:5229 (2018).

## Academic citation

Please use the following citation when referencing this software:

Jens B. Stephansen, Alexander N. Olesen, Mads Olsen, Aditya Ambati, Eileen B. Leary, Hyatt E. Moore, Oscar Carrillo et al. ["Neural network analysis of sleep stages enables efficient diagnosis of narcolepsy."](https://www.nature.com/articles/s41467-018-07229-3). Nature Communications 9, Article number:5229 (2018).

```
@article{Stephansen2018,
author = {Stephansen, Jens B and Olesen, Alexander N and Olsen, Mads and Ambati, Aditya and Leary, Eileen B and Moore, Hyatt E and Carrillo, Oscar and Lin, Ling and Han, Fang and Yan, Han and Sun, Yun L and Dauvilliers, Yves and Scholz, Sabine and Barateau, Lucie and Hogl, Birgit and Stefani, Ambra and Hong, Seung Chul and Kim, Tae Won and Pizza, Fabio and Plazzi, Giuseppe and Vandi, Stefano and Antelmi, Elena and Perrin, Dimitri and Kuna, Samuel T and Schweitzer, Paula K and Kushida, Clete and Peppard, Paul E and Sorensen, Helge B. D. and Jennum, Poul and Mignot, Emmanuel},
doi = {10.1038/s41467-018-07229-3},
journal = {Nature Communications},
number = {5229},
title = {{Neural network analysis of sleep stages enables efficient diagnosis of narcolepsy}},
volume = {9},
year = {2018}
}
```
