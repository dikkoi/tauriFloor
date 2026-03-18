Цель: я кодю только через агента. После КАЖДОГО моего запроса, если ты внёс изменения в рабочее дерево, сделай ОДИН локальный коммит.

Алгоритм:
- выполнить `git status` и `git diff`
- добавить в staging ТОЛЬКО исходники/текст (см. список ниже)
- сделать `git commit` с осмысленным сообщением (1 строка, до ~72 символов)
- НЕ делать `git push` без явной просьбы

Разрешено добавлять (предпочитай точечный `git add <paths>`, НЕ `git add -A`):
- Python: *.py, pyproject.toml, requirements*.txt, Pipfile*, poetry.lock, uv.lock, *.ipynb
- JS/TS: *.js, *.jsx, *.ts, *.tsx, package.json, package-lock.json, pnpm-lock.yaml, yarn.lock
- Web/конфиги: *.html, *.css, *.scss, *.md, *.json (только конфиги), *.yaml, *.yml, *.toml, *.ini
- Скрипты оболочки: *.cmd, *.bat, *.ps1, *.sh
- Rust/Tauri (если есть): *.rs, Cargo.toml, Cargo.lock, src-tauri/tauri.conf.json

Запрещено добавлять / коммитить:
- секреты: .env, *.key, *.pem, credentials*.json, токены/ключи в конфигурациях
- медиа/бинарники/модели/датасеты: *.mp4, *.mov, *.avi, *.mkv, *.ogg, *.wav, *.mp3, *.png, *.jpg, *.jpeg, *.webp, *.gif, *.pdf, *.zip, *.7z, *.rar,
  *.pt, *.pth, *.bin, *.safetensors, *.onnx, *.gguf, *.tflite
- виртуальные окружения, кэши, артефакты сборки, node_modules, dist и т.п.

Если коммит не прошёл из‑за хуков — исправить и сделать НОВЫЙ коммит (не amend), кроме случая когда хук изменил файлы после успешного коммита.

Commit message формат:
- предпочитай `fix: ...`, `feat: ...`, `refactor: ...`, `docs: ...`, `test: ...`, `chore: ...`