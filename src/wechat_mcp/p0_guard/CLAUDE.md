module: src/wechat_mcp/p0_guard/
level: L2
parent: ../../../AGENTS.md
members:
  __init__.py: 子包唯一聚合出口，重导出配置、名单策略、单例 GUI 锁、物理只读挂载、两阶段巡检雷达、游标、标题缓存与附件取件符号
  __main__.py: 模块直接执行入口，转发至 cli.main 支持 `python -m wechat_mcp.p0_guard`
  allowlist.py: 双模式会话门禁引擎（allowlist/denylist），强制非截断精确 Header 否决权、中英内置别名等价与严格字段白名单防泄露过滤
  attachment_scanner.py: 纯本地只读附件扫盘与评分器，采用 dir_fd + O_NOFOLLOW 安全打开、流式 scandir 预算、取消检查与年月目录优先
  attachments.py: 本地明文附件三层阶梯取件管线，默认有界时间窗拒旧同名文件、透传 scan_truncated、统一 deadline 与共享冷却
  cli.py: CLI 参数装配、mcp_server.py 极简挂载钩子、支持混合 env+CLI 的延迟校验自动挂载与跨进程 GUI 锁保护的一次性 CLI
  compat_executor.py: compat 只读模式执行器与客户端限额校验器，严禁 Cmd+F 全局搜并在单一 GUI 锁内先验新鲜完整 Header 再读正文/资料
  config.py: 严格单语义配置加载层，逐源校验 mode、透传 allow_empty_denylist、锁死服务端消息/切群配额与路径隔离
  cursor_store.py: 确定性消息指纹游标存储层，含跨进程 flock 逐键合并、坏 UTF-8/JSON 去重隔离、周期性重复窗口缺口检测与后置原子提交
  gui_lock.py: 全局唯一进程内 GUI 锁单例与跨进程 flock 互斥注册中心，消灭 `__main__` 双锁并严格 fail-closed
  pinned_radar.py: 两阶段红点巡检编排引擎，锁内加载状态、页>=2 异常报错不提交、冲突分支零副作用写盘与完整非截断 Header 绝对否决
  radar_adapter.py: 两阶段 GUI 边界协议与对齐上游真实 `_RowAvatarGeometry(present/av_top/av_right)`、唯一重定位及锁屏/黑帧分离的生产适配层
  red_dot_detector.py: 纯 Pillow RGB/HSV 连通域角标检测（支持 1x/2x 与亮暗模式、严格外沿突出规则零头像红噪误报）及黑帧判定
  server_guard.py: MCPServer 双重防线挂载层，执行 strict/compat 只读画像、compat 零 Cmd+F 读前鉴权、唯一 GUI 锁接入与会话绑定文件检索
  title_cache.py: 原子落盘（含父目录 fsync）、跨进程 flock 逐键合并（歧义单调不退）、按内容哈希去重损坏隔离与标题映射缓存
  yaml_loader.py: 单一语义严格 JSON/YAML 解析器，拒绝单引号尾随垃圾、内联数组空元素、重复键、Tab 缩进与未消费尾部
protocol: 变更时更新此头部，然后检查 CLAUDE.md
