# leaddbs-models

Pre-trained networks that Lead-DBS 4.0 (`leaddbs` on PyPI) downloads on first use, converted to
ONNX so they run under `onnxruntime` without TensorFlow or PyTorch. The files are published as
release assets, never committed; `leaddbs` pins each one by name and SHA-256.

Releases are per model version (`synthseg-2.0`, `easyreg-v10`); `leaddbs` downloads
`https://github.com/JPPayonk/leaddbs-models/releases/download/<release>/<file>`.

## Contents

| File | Network | Source weights | Licence |
| --- | --- | --- | --- |
| `synthseg_robust_2.0.onnx` | SynthSeg-robust 2.0: T1 (any contrast) → 33 aseg posteriors | FreeSurfer `synthseg_robust_2.0.h5` | FreeSurfer, modified |
| `synthseg_parc_2.0.onnx` | SynthSeg 2.0 cortical parcellation → 69 aparc posteriors | FreeSurfer `synthseg_parc_2.0.h5` | FreeSurfer, modified |
| `easyreg_v10.onnx` | EasyReg: two brains (T1 or other contrast) → the velocity field between them | FreeSurfer `easyreg_v10_230103.h5` | FreeSurfer, modified |

Digests of the files and of the weights they were converted from: `synthseg/manifest.json` and
`easyreg/manifest.json`, copies of the `dist/manifest.json` each conversion writes.

## Licences

The **model files** are derived from weights distributed with FreeSurfer and remain under the
[FreeSurfer Software License Agreement](LICENSES/FreeSurfer.txt). They are modified versions in the
sense of that agreement: the networks and weights are unchanged, but converted from Keras HDF5 to
ONNX, and each network graph is exported separately. See [`synthseg/NOTICE.md`](synthseg/NOTICE.md)
and [`easyreg/NOTICE.md`](easyreg/NOTICE.md).

EasyReg's network architecture is VoxelMorph's, built with Neurite, both under the
[Apache License 2.0](LICENSES/Apache-2.0.txt); the model file holds none of their code.

The **conversion scripts** in this repository are
[GPL-3.0-or-later](LICENSES/GPL-3.0-or-later.txt), like `leaddbs`, with one exception: `build()` in
`easyreg/convert.py` restates the model set-up of FreeSurfer's `mri_easyreg` (the `VxmDense`
configuration and the two-way model the weight file was saved from) and stays under the FreeSurfer
Software License Agreement.

Each `.onnx` file carries the FreeSurfer Software License Agreement, including the preface required
by B.1(b), in its `license_text` metadata. The model files are distributed separately from the
GPL-licensed `leaddbs` wheel.

**Research software.** FreeSurfer designed these models for research purposes only. They have not
been reviewed or approved by the FDA or any other agency. Clinical applications are neither
recommended nor advised.

## Reproducing the files

```bash
python synthseg/convert.py --mri-synthseg <leaddbs-3.2.1>/ext_libs/SynthSeg/mri_synthseg --out dist/
```

in Lead-DBS 3.2.1's `synthseg` conda environment (TensorFlow 2.13) with `tf2onnx==1.16.1` and
`onnx==1.16.2` added, e.g. through a `--system-site-packages` venv on top of it. The script builds
each graph with FreeSurfer's own `mri_synthseg`, so the export is the network that script runs.

```bash
python easyreg/convert.py --mri-easyreg <leaddbs-3.3>/ext_libs/EasyReg/mri_easyreg \
    --weights easyreg_v10_230103.h5 --out dist/
```

with FreeSurfer's weight file, in the environment the script's docstring describes. The script
builds the network with `mri_easyreg`'s configuration and reads its constants from it.

## Citing

- SynthSeg: B. Billot et al., *Medical Image Analysis* 2023,
  [doi:10.1016/j.media.2023.102789](https://doi.org/10.1016/j.media.2023.102789). Robust version:
  B. Billot et al., *PNAS* 2023,
  [doi:10.1073/pnas.2216399120](https://doi.org/10.1073/pnas.2216399120).
- EasyReg: J. E. Iglesias, *Scientific Reports* 2023,
  [doi:10.1038/s41598-023-33781-0](https://doi.org/10.1038/s41598-023-33781-0), and, as its
  [documentation](https://surfer.nmr.mgh.harvard.edu/fswiki/EasyReg) asks, SynthMorph:
  M. Hoffmann et al., *IEEE Transactions on Medical Imaging* 2022,
  [doi:10.1109/TMI.2021.3116879](https://doi.org/10.1109/TMI.2021.3116879).

## FreeSurfer Software License Agreement

<details>
<summary>Full text</summary>

```text
All or portions of this licensed product (such portions are the "Software") have been obtained under license from The General Hospital Corporation "MGH" and are subject to the following terms and conditions:

         FreeSurfer Software License Agreement ("Agreement")
                    Version 1.0 (February 2011)

This Agreement covers contributions to and downloads from the
FreeSurfer project ("FreeSurfer") maintained by The General Hospital
Corporation, Boston MA, USA ("MGH"). Part A of this Agreement applies to
contributions of software and/or data to FreeSurfer (including making
revisions of or additions to code and/or data already in FreeSurfer). Part
B of this Agreement applies to downloads of software and/or data from
FreeSurfer. Part C of this Agreement applies to all transactions with
FreeSurfer. If you distribute Software (as defined below) downloaded from
FreeSurfer, all of the paragraphs of Part B of this Agreement must be
included with and apply to such Software.

Your contribution of software and/or data to FreeSurfer (including prior
to the date of the first publication of this Agreement, each a
"Contribution") and/or downloading, copying, modifying, displaying,
distributing or use of any software and/or data from FreeSurfer
(collectively, the "Software") constitutes acceptance of all of the
terms and conditions of this Agreement. If you do not agree to such
terms and conditions, you have no right to contribute your
Contribution, or to download, copy, modify, display, distribute or use
the Software.

PART A. CONTRIBUTION AGREEMENT - License to MGH with Right to Sublicense
("Contribution Agreement").

1. As used in this Contribution Agreement, "you" means the individual
   contributing the Contribution to FreeSurfer and the institution or
   entity which employs or is otherwise affiliated with such
   individual in connection with such Contribution.

2. This Contribution Agreement applies to all Contributions made to
   FreeSurfer, including without limitation Contributions made prior to
   the date of first publication of this Agreement. If at any time you
   make a Contribution to FreeSurfer, you represent that (i) you are
   legally authorized and entitled to make such Contribution and to
   grant all licenses granted in this Contribution Agreement with
   respect to such Contribution; (ii) if your Contribution includes
   any patient data, all such data is de-identified in accordance with
   U.S. confidentiality and security laws and requirements, including
   but not limited to the Health Insurance Portability and
   Accountability Act (HIPAA) and its regulations, and your disclosure
   of such data for the purposes contemplated by this Agreement is
   properly authorized and in compliance with all applicable laws and
   regulations; and (iii) you have preserved in the Contribution all
   applicable attributions, copyright notices and licenses for any
   third party software or data included in the Contribution.

3. Except for the licenses granted in this Agreement, you reserve all
   right, title and interest in your Contribution.

4. You hereby grant to MGH, with the right to sublicense, a
   perpetual, worldwide, non-exclusive, no charge, royalty-free,
   irrevocable license to use, reproduce, make derivative works of,
   display and distribute the Contribution. If your Contribution is
   protected by patent, you hereby grant to MGH, with the right to
   sublicense, a perpetual, worldwide, non-exclusive, no-charge,
   royalty-free, irrevocable license under your interest in patent
   rights covering the Contribution, to make, have made, use, sell and
   otherwise transfer your Contribution, alone or in combination with
   any other code.

5. You acknowledge and agree that MGH may incorporate your
   Contribution into FreeSurfer and may make FreeSurfer available to members
   of the public on an open source basis under terms substantially in
   accordance with the Software License set forth in Part B of this
   Agreement. You further acknowledge and agree that MGH shall
   have no liability arising in connection with claims resulting from
   your breach of any of the terms of this Agreement.

6. YOU WARRANT THAT TO THE BEST OF YOUR KNOWLEDGE YOUR CONTRIBUTION
   DOES NOT CONTAIN ANY CODE THAT REQURES OR PRESCRIBES AN "OPEN
   SOURCE LICENSE" FOR DERIVATIVE WORKS (by way of non-limiting
   example, the GNU General Public License or other so-called
   "reciprocal" license that requires any derived work to be licensed
   under the GNU General Public License or other "open source
   license").

PART B. DOWNLOADING AGREEMENT - License from MGH with Right to Sublicense
("Software License").

1. As used in this Software License, "you" means the individual
   downloading and/or using, reproducing, modifying, displaying and/or
   distributing the Software and the institution or entity which
   employs or is otherwise affiliated with such individual in
   connection therewith. The General Hospital Corporation ("MGH")
   hereby grants you, with right to sublicense, with
   respect to MGH's rights in the software, and data, if any,
   which is the subject of this Software License (collectively, the
   "Software"), a royalty-free, non-exclusive license to use,
   reproduce, make derivative works of, display and distribute the
   Software, provided that:

(a) you accept and adhere to all of the terms and conditions of this
Software License;

(b) in connection with any copy of or sublicense of all or any portion
of the Software, all of the terms and conditions in this Software
License shall appear in and shall apply to such copy and such
sublicense, including without limitation all source and executable
forms and on any user documentation, prefaced with the following
words: "All or portions of this licensed product (such portions are
the "Software") have been obtained under license from The General Hospital
Corporation "MGH" and are subject to the following terms and
conditions:"

(c) you preserve and maintain all applicable attributions, copyright
notices and licenses included in or applicable to the Software;

(d) modified versions of the Software must be clearly identified and
marked as such, and must not be misrepresented as being the original
Software; and

(e) you consider making, but are under no obligation to make, the
source code of any of your modifications to the Software freely
available to others on an open source basis.

2. The license granted in this Software License includes without
   limitation the right to (i) incorporate the Software into
   proprietary programs (subject to any restrictions applicable to
   such programs), (ii) add your own copyright statement to your
   modifications of the Software, and (iii) provide additional or
   different license terms and conditions in your sublicenses of
   modifications of the Software; provided that in each case your use,
   reproduction or distribution of such modifications otherwise
   complies with the conditions stated in this Software License.

3. This Software License does not grant any rights with respect to
   third party software, except those rights that MGH has been
   authorized by a third party to grant to you, and accordingly you
   are solely responsible for (i) obtaining any permissions from third
   parties that you need to use, reproduce, make derivative works of,
   display and distribute the Software, and (ii) informing your
   sublicensees, including without limitation your end-users, of their
   obligations to secure any such required permissions.

4. The Software has been designed for research purposes only and has
   not been reviewed or approved by the Food and Drug Administration
   or by any other agency. YOU ACKNOWLEDGE AND AGREE THAT CLINICAL
   APPLICATIONS ARE NEITHER RECOMMENDED NOR ADVISED. Any
   commercialization of the Software is at the sole risk of the party
   or parties engaged in such commercialization. You further agree to
   use, reproduce, make derivative works of, display and distribute
   the Software in compliance with all applicable governmental laws,
   regulations and orders, including without limitation those relating
   to export and import control.

5. The Software is provided "AS IS" and neither MGH nor any
   contributor to the software (each a "Contributor") shall have any
   obligation to provide maintenance, support, updates, enhancements
   or modifications thereto. MGH AND ALL CONTRIBUTORS SPECIFICALLY
   DISCLAIM ALL EXPRESS AND IMPLIED WARRANTIES OF ANY KIND INCLUDING,
   BUT NOT LIMITED TO, ANY WARRANTIES OF MERCHANTABILITY, FITNESS FOR
   A PARTICULAR PURPOSE AND NON-INFRINGEMENT. IN NO EVENT SHALL
   MGH OR ANY CONTRIBUTOR BE LIABLE TO ANY PARTY FOR DIRECT,
   INDIRECT, SPECIAL, INCIDENTAL, EXEMPLARY OR CONSEQUENTIAL DAMAGES
   HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY ARISING IN ANY WAY
   RELATED TO THE SOFTWARE, EVEN IF MGH OR ANY CONTRIBUTOR HAS
   BEEN ADVISED OF THE POSSIBILITY OF SUCH DAMAGES. TO THE MAXIMUM
   EXTENT NOT PROHIBITED BY LAW OR REGULATION, YOU FURTHER ASSUME ALL
   LIABILITY FOR YOUR USE, REPRODUCTION, MAKING OF DERIVATIVE WORKS,
   DISPLAY, LICENSE OR DISTRIBUTION OF THE SOFTWARE AND AGREE TO
   INDEMNIFY AND HOLD HARMLESS MGH AND ALL CONTRIBUTORS FROM AND
   AGAINST ANY AND ALL CLAIMS, SUITS, ACTIONS, DEMANDS AND JUDGMENTS
   ARISING THEREFROM.

6. None of the names, logos or trademarks of MGH or any of
   MGH's affiliates or any of the Contributors, or any funding
   agency, may be used to endorse or promote products produced in
   whole or in part by operation of the Software or derived from or
   based on the Software without specific prior written permission
   from the applicable party.

7. Any use, reproduction or distribution of the Software which is not
   in accordance with this Software License shall automatically revoke
   all rights granted to you under this Software License and render
   Paragraphs 1 and 2 of this Software License null and void.

8. This Software License does not grant any rights in or to any
   intellectual property owned by MGH or any Contributor except
   those rights expressly granted hereunder.

PART C. MISCELLANEOUS

This Agreement shall be governed by and construed in accordance with
the laws of The Commonwealth of Massachusetts without regard to
principles of conflicts of law. This Agreement shall supercede and
replace any license terms that you may have agreed to previously with
respect to FreeSurfer.
```

</details>
