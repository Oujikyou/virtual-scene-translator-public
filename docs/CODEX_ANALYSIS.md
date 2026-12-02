# 可配置 Responses API 分析

用户可以配置 Responses Base URL、模型名称与自己的 API Key，应用配置后再分析图片。结果先进入二维预览，仍需显式点击生成。此模式会把图片和提示词发送到所填地址，并使用该地址对应的额度；本地入口不自动转入 API 模式。

## 配置与凭据

`company_api` 管理地址、模型和凭据，文件名及接口字段保留兼容。`snapshot()` 不回传 Key，`get_configuration()` 仅供后端使用。Key 可只保留在内存，也可选 Windows DPAPI 本机加密保存。配置文件、认证文件和运行缓存不进入源码或发布包。

更换网关时重新填写 Key；空 Key 只允许同一地址复用当前配置。地址不得嵌入账号、Key、查询参数或片段。公开文档和页面不预置私人网关。

## HTTP 与后端

- `POST /api/analyze` 的 `analysis_provider` 为 `local/codex`，默认 local。
- `GET /api/environment` 返回后端状态与不含 Key 的公开配置。
- `POST /api/company/config` 接收 `base_url/model/api_key/remember`，遵循 Host、Origin、session 校验；任务执行时不能切换配置。
- 应用配置和刷新状态不启动图片分析。

`company_responses.run_analysis` 发送图片 data URL、提示词与 JSON Schema，读取 Responses SSE，完整 `response.completed` 后才返回 JSON。默认`timeout=None`不设总时限，也可显式传入正有限秒数；连接检查保留独立超时。不自动重试或执行模型代码。Key 只用于指定地址的 Authorization 头，不跟随 HTTP 重定向；错误信息避免泄露原始服务响应或凭据。

`codex_vision` 返回统一二维契约，轮廓标记为 `boundary_draft`，不能冒充像素测量。`codex_client` 保留可独立使用的 CLI 适配；HTTP API 路径不依赖 CLI 登录。

认证、网络、额度和输出错误写入当前任务日志，失败不引发另一后端的请求。`on_usage` 只报告非负 token 数，不包含凭据，不根据 token 数推算用户余额。

接口资料：[图片输入](https://developers.openai.com/api/docs/guides/images-vision/)、[结构化输出](https://developers.openai.com/api/docs/guides/structured-outputs/)、[自定义 provider](https://developers.openai.com/codex/config-advanced/)。回归使用模拟 HTTP/SSE 与合成图像，公开仓库不包含真实请求、Key 或服务验证记录。
