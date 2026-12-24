# DrProbe Cloud Build

用于验证 [JMultiSliceLib](https://github.com/ju-bar/JMultiSliceLib/tree/079ff30ac9b3c7414e34c1964b4295ca5ad7836c) 的 Windows x64 云端构建流程。

目标源码提交为 `079ff30ac9b3c7414e34c1964b4295ca5ad7836c`。该公开版本与 Dr. Probe GUI 内置核心的一致性尚待验证。

## Windows 环境自检

自检的范围是启动 Windows 构建机、记录环境信息并上传一个小型 JSON 文件。运行记录和临时产物见 [GitHub Actions](../../actions)。

自检不安装 CUDA 或 oneMKL，不编译模拟程序，也不运行 GPU 计算。通过自检只能确认云端工作流和产物传递正常。

## 数据范围

本仓库仅用于公开的构建配置和测试。请勿提交实验样品、模拟输入、计算结果或访问凭据。
