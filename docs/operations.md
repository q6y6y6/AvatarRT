# 网关运维与 HTTPS 代理

个人使用优先按 [RTX 3060 部署指南](deployment/linux-rtx3060.md)做 SSH 本机转发。多人访问时，网关仍监听回环地址，只有反向代理对外提供 HTTPS。网关不提供用户登录、访问授权或按用户隔离的人物库。先为整个站点配置身份验证、访问限制和可用的 TLS 证书。保持对话、合成和人物服务端口仅本机可达。

## 在子路径提供通话页

假设浏览器地址为 `https://avatar.example.org/studio/`，网关为 `127.0.0.1:19380`。在工作目录创建 `site.env`，或将以下两行加入已有部署配置文件。先用原配置停服，再用新配置执行预检和启动。直接运行网关时使用 `--public-origin https://avatar.example.org --no-library`。

```dotenv
AVATARRT_PUBLIC_ORIGIN=https://avatar.example.org
AVATARRT_LIBRARY=0
```

```sh
repo/scripts/rtx3060 --env-file site.env doctor
repo/scripts/rtx3060 --env-file site.env start
```

来源必须与浏览器的 `location.origin` 一致，只写协议、域名和非默认端口，末尾不带斜杠或路径。切回 SSH 本机浏览器访问时删除此项并重启，否则 WebSocket 来源会不匹配。无 `Origin` 的客户端也能访问，不能靠来源检查代替身份验证。

将以下映射加入 Nginx 的 `http` 块。

```nginx
map $http_upgrade $avatarrt_connection {
    default upgrade;
    ''      close;
}
```

将下列位置加入**已有访问控制的 HTTPS 站点**的 `server` 块。按实例替换本机端口。

```nginx
location = /studio {
    return 308 /studio/$is_args$args;
}

location ^~ /studio/ {
    proxy_pass http://127.0.0.1:19380/;
    proxy_http_version 1.1;
    proxy_set_header Upgrade $http_upgrade;
    proxy_set_header Connection $avatarrt_connection;
    proxy_read_timeout 90s;
}
```

`/studio/` 和 `proxy_pass` 结尾的斜杠让代理去掉前缀，浏览器在同一路径加载页面资源、麦克风处理器和 `wss` 连接。保留原始 `Origin`，不要覆盖成允许的站点。修改后用 `nginx -t` 检查，再按站点流程重载。详见 Nginx 的 [URI 转发](https://nginx.org/en/docs/http/ngx_http_proxy_module.html#proxy_pass)和 [WebSocket 升级](https://nginx.org/en/docs/http/websocket.html)。

关闭人物库后仍可使用当前人物。验证 `/studio/api/capabilities` 返回 200 且 `library=false`，`/studio/api/avatars` 应返回 404。人物服务本机接口和已保存素材仍存在。仅在可信站点启用 `AVATARRT_LIBRARY=1`，大文件上传可在上述位置内设置 `client_max_body_size 130m;`，为最大 128 MiB 的原片预留表单开销。

## 外部模型凭据

本地四服务无需密钥。使用[独立网关](installation.md)连接外部服务时，通过 `--llm-key-file` 和 `--tts-key-file` 指定各自的密钥文件，每个文件只放一行 ASCII 令牌，不写 `Bearer` 前缀。密钥文件应放在仓库外，仅允许运行用户读取。角色提示使用 `--system-prompt-file`，不应包含密钥。

默认探测 `/health` 时不发送令牌。需要鉴权时显式配置 `--llm-health-url` 或 `--tts-health-url`，只有与对应推理端点同协议、主机、端口的探测地址才会携带令牌。

## 验收和恢复

在服务主机上执行。命名实例需替换配置文件和网关端口。

```sh
repo/scripts/rtx3060 --env-file site.env status
curl -fsS http://127.0.0.1:19380/health
curl -sS -i http://127.0.0.1:19380/ready
curl -fsS http://127.0.0.1:19380/api/capabilities
curl -fsS http://127.0.0.1:19380/metrics | grep -E '^avatarrt_(turns_|errors_|voice_ack_)'
```

| 现象 | 检查和处理 |
| --- | --- |
| 页面可见，麦克风不可用 | 检查浏览器的 HTTPS 证书、站点权限和 `assets/mic-pcm.js`。从 `/studio/` 进入，确认脚本、待机画面和 `api/capabilities` 都在该前缀内。 |
| WebSocket 未返回 101 | 403 时核对实际来源和配置，400 时检查请求路径、升级头和查询参数。握手后出现 1013 时查会话占用、人物切换与网络积压。 |
| `/health` 正常但 `/ready` 返回 503 | 在 `services` 中定位失败的上游，查对应的 `logs/{服务名}.log`。恢复上游后再次检查 `/ready`，已断开的通话需重连。 |
| `/ready` 返回 200 仍无法新建通话 | 对照 `sessions` 和 `max_sessions`，挂断不用的通话。预览、等待授权和拒绝授权都不占用名额，已接通后只关麦仍占用名额。就绪检查不预留会话或显存。 |
| 升级、修改角色或更换配置 | 先用旧配置 `stop`，更新后再用新配置 `doctor`、`start`、`status`。失败时保留日志，恢复原代码、模型和配置后重启。 |

在浏览器实际说一句话，确认转写、语音和口型同步，再开口打断并验证下一轮。服务端首帧写入时间不含识别与播放，终端测量见[语音协议](protocol.md)。

RTX 启动器使用临时的用户级 systemd 服务。登录会话结束或主机重启后的存活取决于主机管理策略。它不配置开机自启、自动拉起或日志轮转。按部署方的保留策略限制日志和人物素材访问，变更前停服备份人物库及配置。

## 核对通话轮次

在同一次 `GET /metrics` 的结果里，`avatarrt_turns_total` 应等于下表五项之和。只有引用有效转写、被网关受理的提问才会增加轮次。计数随网关重启清零。

| 指标 | 含义 |
| --- | --- |
| `avatarrt_turns_active` | 正在生成、传输或等待客户端确认播完。收到 `end` 后仍需 `played`。 |
| `avatarrt_turns_played_total` | 客户端确认播完，问答进入历史。 |
| `avatarrt_turns_interrupted_total` | 说话打断、手动停止或下一轮替换了上一轮。 |
| `avatarrt_turns_failed_total` | 模型、媒体处理失败或等待播放进度超时。即使错误通知发送失败，该轮也只计一次。 |
| `avatarrt_turns_abandoned_total` | 轮次完成前连接中断、网关关闭或向客户端发包失败。 |

`avatarrt_errors_total` 单独统计已写出的错误事件，也会包含语音识别失败、过期转写等未受理请求。排查断线时可查看 `avatarrt_voice_ack_timeouts_total`。它统计客户端因未收到麦克风帧确认而以 4008 关闭连接的次数，不记录关闭说明。网络中断导致关闭码无法送达时，这一项不会增加。
