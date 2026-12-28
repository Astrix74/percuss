# Percuss

室性早搏是心室提前发出电信号引起的一次心跳。Percuss 用虚拟病人生成心电图，训练一个小型神经网络，让它根据十二导联心电图判断早搏从左心室还是右心室开始，再估计各个部位的可能性。最后用医生在治疗中记录的位置核对答案。

## 现在能判断到什么程度

**左右大多能分对，左侧容易漏判，也没有胜过简单方法。** 终考中，同时找到早搏和正常心跳的 234 人里，模型分对了 215 人。左侧 52 人里只认出 35 人。只看一条名为 V2 的波形，答对的人数就一样多。

细分部位的第一名经常猜错。看[终考结果](study/results.md)时，请同时看模型列了多少个候选部位、其中有多少次包含正确答案。

## 从模拟到真人检验

```mermaid
flowchart LR
    A[心脏和躯干模型] --> B[虚拟病人]
    B --> C[模拟心跳和已知起点]
    C --> D[训练网络]
    E[试验组心电图和已知起点] --> F[选择训练设置并校准概率]
    D --> F
    F --> G[固定模型和评分规则]
    H[终考心电图] --> I[预测左右和部位]
    G --> I
    I --> J[核对答案]
    K[终考记录的起点] --> J
```

## 安装和小规模试跑

待代码分层合并后补写

## 从哪里开始读

待代码分层合并后补写

## 通用考场

外接模型示例 `my_locator:Prior` 只按各块的出现次数分配概率。

```python
import numpy as np


class Prior:
    name = "prior"

    def fit(self, x, patch, fold):
        counts = np.bincount(patch, minlength=48) + 1
        self.prob = counts / counts.sum()

    def predict(self, x):
        return np.tile(self.prob, (len(x), 1))
```

仅供研究和教学，不能用于诊断。代码采用 [MIT 许可证](LICENSE)，数据另有[来源和许可](docs/data.md)。
