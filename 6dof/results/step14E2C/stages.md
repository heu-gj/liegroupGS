# Step14E-2C 分阶段远端核验

[实验分支](https://github.com/heu-gj/liegroupGS/tree/exp/step14e2c-adaptive-deeplie-refinement) 继承 [Step14E-2](https://github.com/heu-gj/liegroupGS/commit/143e91f903c9fefb9955256e212bdf64101edf02)。以下为各阶段推送后从远端分支读回的 SHA，已与当时的本地 HEAD 比对。

|阶段|工作|远端提交|
|---|---|---|
|A|历史核验与预登记|[30aef9438ca50a1bd57e6fecf12d0134d20789dd](https://github.com/heu-gj/liegroupGS/commit/30aef9438ca50a1bd57e6fecf12d0134d20789dd)|
|B|真实输入及坐标检查|[2288e47bf4d30c8deda579aa520867380a22bf6d](https://github.com/heu-gj/liegroupGS/commit/2288e47bf4d30c8deda579aa520867380a22bf6d)|
|C|模型、损失和数值检查|[0743f1a7bdf5776417ed16a4d4cac33f3fa3c2da](https://github.com/heu-gj/liegroupGS/commit/0743f1a7bdf5776417ed16a4d4cac33f3fa3c2da)|
|D|Smoke 和主要三折 Pilot|[89e9d2c05985cf8b2970250a70a882fa528e4622](https://github.com/heu-gj/liegroupGS/commit/89e9d2c05985cf8b2970250a70a882fa528e4622)|
|E|保护、解耦和跨度消融|[2e6a9543ccae23bb2b77ee844a69972c4dc59bec](https://github.com/heu-gj/liegroupGS/commit/2e6a9543ccae23bb2b77ee844a69972c4dc59bec)|
|F|14 折与步数稳定性|[d102e9dc9847c8db91b294a2d4eb6b5b71bffe94](https://github.com/heu-gj/liegroupGS/commit/d102e9dc9847c8db91b294a2d4eb6b5b71bffe94)|
|G|混合真实输入|[c0de46aecefb1b1bcd7400de2f29d497063937ff](https://github.com/heu-gj/liegroupGS/commit/c0de46aecefb1b1bcd7400de2f29d497063937ff)|
|H|FULL 导出和预测封存|[5b80931de917d4f68cd289904b5db5203133c72b](https://github.com/heu-gj/liegroupGS/commit/5b80931de917d4f68cd289904b5db5203133c72b)|
|P|追加三折事后验收|[6775de1a0a5da3abe3a45e84d283827be6b341f0](https://github.com/heu-gj/liegroupGS/commit/6775de1a0a5da3abe3a45e84d283827be6b341f0)|

阶段 I 包含本清单及完整报告。可在[本文件提交历史](https://github.com/heu-gj/liegroupGS/commits/exp/step14e2c-adaptive-deeplie-refinement/6dof/results/step14E2C/stages.md)中查看该提交。
