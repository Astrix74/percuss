# Materials distributed with Percuss

The MIT license covers the project code. It does not replace the terms of other works. The package is for research and teaching.

## Anatomy and simulated signals

- [Cristobal Rodero and colleagues, four-chamber heart shapes](https://doi.org/10.5281/zenodo.4593739) and [source CT heart meshes](https://doi.org/10.5281/zenodo.4590294), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We extracted and simplified the ventricles, fitted valve rings, defined regions and simulated activation. The report and explorer show a reference geometry, not patient anatomy.
- [Jule Bender and colleagues, torso geometries and electrodes](https://doi.org/10.5281/zenodo.20086105), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We placed the heart, projected electrode positions and computed lead fields. Simulated examples, training inputs, derived illustrations, quiz examples and the 48 synthetic records in `percuss/bench/demo.npz` use these sources.

## Reference models and measurements

The five layerspeed-v4 networks were trained on simulations. The ten origin-v5 networks were trained on ECGs and ablation sites of 314 patients in the [Zheng et al. dataset](https://doi.org/10.6084/m9.figshare.c.4668086.v2), and five of them start from weights learned on simulations. Settings, calibration, the V2 comparator and aggregate scores also use the same dataset. See the [data paper](https://doi.org/10.1038/s41597-020-0440-8). The package includes a fixed list of public record keys to reproduce the development split. It does not distribute the clinical archives, ECGs, individual labels or predictions. The [waveform](https://api.figshare.com/v2/articles/9249308) and [diagnosis](https://api.figshare.com/v2/articles/9248786) entries did not state a file license at review. Check current terms and permissions before use or redistribution.

## ECGFounder research comparison

The twelve-lead feature extractor and preprocessing in `checks/origin/founder.py` adapt [ECGFounder](https://github.com/PKUDigitalHealth/ECGFounder) by Shenda Hong and colleagues, specifically [net1d.py](https://github.com/PKUDigitalHealth/ECGFounder/blob/master/net1d.py), [dataset.py](https://github.com/PKUDigitalHealth/ECGFounder/blob/master/dataset.py), and [util.py](https://github.com/PKUDigitalHealth/ECGFounder/blob/master/util.py). The [twelve-lead checkpoint](https://huggingface.co/PKUDigitalHealth/ECGFounder/tree/d9b1793951b2342f5f7e84f1ac03cd37f8a08724) is used locally and excluded from distribution.

[MIT License](https://github.com/PKUDigitalHealth/ECGFounder/blob/master/LICENSE)

Copyright (c) 2025 PKUDigitalHealth

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Browser code

The offline pages bundle three.js with its MIT notice. The notice follows.

The MIT License

Copyright © 2010-2026 three.js authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
