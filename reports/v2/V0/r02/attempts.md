# V0 运行记录

2026-12-20，Stella Linux CPU。交接 ZIP 的 SHA-256 为 6db28a7de5a2bacd029e5427eabde7592bebff046def2ce45459db7564d7c72c。

1. 单一索引优先的离线安装未解析到 filelock 4.7.0。仅在本机已有两个受信缓存中重新按原锁匹配，15 个包均安装，uv pip check 通过。旧 HEAD 初检为 55 passed。
2. Z00-r01 在 f55aad88d98daa009d79e30d1509c21309ec3c75 的环境核对中退出 1。元数据 typing_extensions 与锁文件 typing-extensions 仅包名分隔符不同。失败日志及依赖原文保留在外部 V0 证据。
3. Z00-r02 的源码为 fd60f863e64c93de4596c911762b2fc3dcc508ae。改用标准包名归一化并保留版本字符串精确比较。独立临时克隆的旧程序原样运行。validate 及 pytest 退出 0，55 项通过，5 个标签和源码差分核对通过。只读历史记录，未训练、未生成新版数据。
