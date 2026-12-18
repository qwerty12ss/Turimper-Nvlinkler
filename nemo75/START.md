# Запуск NemoChonk Nano на двух RTX 2080 Ti

Профиль `nano` в [Turimper](../turimper) обслуживает один текстовый запрос за раз через локальный Unix-сокет. Он использует исходные веса MXFP4 и жадный выбор токенов. По умолчанию доступны 524 288 позиций вместе с ответом, динамический кэш и адаптивный MTP до пяти кандидатов. Установка Qwen, Docker или отдельного роутера для этого профиля не требуется.

[Графики и результаты](experiments/boost/REPORT.md) · [Что ускорили и что ещё проверить](OPTIMIZATION.md) · [Устройство движка](README.md)

## 1. Проверить машину

Испытанный стенд — Ubuntu 24.04 x86-64, Python 3.12.3, CUDA Toolkit 13.0.88, два Xeon E5-2686 v4, 125 ГиБ RAM. Обе RTX 2080 Ti модифицированы до **22 ГиБ каждая** и связаны мостом NVLink (NV2). Лимит мощности на стенде 220 Вт на карту. Штатные 11 ГиБ на карту этот профиль не поддерживает. Нужен запас памяти и на CPU. Только закреплённый банк экспертов занимает около 42 ГиБ, при загрузке требуются дополнительные буферы. Под веса выделите около 59 ГиБ на диске плюс место для окружения, CUDA и сборки.

Установите драйвер NVIDIA, совместимый с CUDA 13, и полный Toolkit с nvcc и cuBLASLt. В сеансе обычного пользователя должен работать `systemd --user`. Следующие команды рассчитаны на Bash.

```bash
sudo apt-get install git build-essential python3-venv numactl libnuma1
git clone https://github.com/qwerty12ss/Turimper-Nvlinkler.git
cd Turimper-Nvlinkler
export CUDA_HOME=/usr/local/cuda
"$CUDA_HOME/bin/nvcc" --version
nvidia-smi
nvidia-smi topo -m
free -h
systemctl --user show-environment >/dev/null
./turimper pair
```

Дальше все команды выполняются из корня репозитория. `pair` ищет первую подходящую пару по модели, объёму VRAM и двустороннему соединению NV. Проверьте поля `indices`, `link` и `numa`. Сервис сам передаёт UUID в CUDA и привязывает процесс к NUMA-узлу первой карты, если он известен. Перед загрузкой освободите обе карты. На стенде в длинном декоде на одной из них оставалось лишь около 273 МиБ. Если активен системный `local-model-router`, запуск Nano будет отклонён.

## 2. Установить зависимости и забрать модель

```bash
python3 -m venv nemo75/.venv
nemo75/.venv/bin/python -m pip install --upgrade pip
nemo75/.venv/bin/python -m pip install torch==2.13.0+cu130 --index-url https://download.pytorch.org/whl/cu130
nemo75/.venv/bin/python -m pip install -r nemo75/requirements.txt
./nemo75/env.sh -c 'import torch; print(torch.__version__, torch.cuda.get_arch_list()); assert "sm_75" in torch.cuda.get_arch_list()'

export MODEL="$HOME/.local/share/ai-models/NemoChonk-Nano-95B-A7B-Preview"
mkdir -p "$MODEL"
nemo75/.venv/bin/hf download mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --revision 9cd610c3f4de49ebdaed5ca745acee74757713d6 \
  --local-dir "$MODEL"
```

[Ревизия модели и условия использования](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/9cd610c3f4de49ebdaed5ca745acee74757713d6). Загрузка составляет около 63,3 ГБ. Можно сначала добавить `--dry-run` к команде `hf download`. Если модель уже есть, пропустите загрузку и разместите каталог или символьную ссылку по указанному пути. Переменная `MODEL` нужна команде загрузки, движок сам ищет этот путь относительно домашнего каталога. Нужны четыре части safetensors, индекс, `params.json` и `tekken.json`.

## 3. Собрать и проверить

```bash
export TURIMPER_STATE="$HOME/.local/state/nemo75"
mkdir -p -m 700 "$TURIMPER_STATE"
./nemo75/build.sh
./turimper check nano
for t in session cache checkpoints mtp_depth repeat tekken; do
  ./nemo75/env.sh "nemo75/test_$t.py" || break
done
```

Сборка создаёт 12 библиотек в каталоге состояния. Если переназначаете его, используйте один абсолютный путь при сборке, запуске и работе клиента. [env.sh](env.sh) автоматически выбирает локальную `.venv`. Запасной путь в `/opt` оставлен для исходного стенда. Проверка `check` охватывает пару GPU, P2P, схему и индекс весов, загрузку нативного кода. Контрольные суммы содержимого всех частей весов она не вычисляет.

Расширенные проверки CUDA запускайте на свободной паре до старта сервиса.

```bash
for t in storage slots 512 score radix cuda; do
  ./nemo75/env.sh "nemo75/test_$t.py" || break
done
```

## 4. Запустить и получить первый ответ

```bash
./turimper serve nano
./turimper status nano
tail -n 40 "$TURIMPER_STATE/server.log"
```

Первая загрузка и прогрев могут занять больше минуты. Повторяйте `./turimper status nano` до `state=ready`. Убедитесь, что `context` равен 524288, `mtp_policy` равен `cost` и `mtp_depth` равен 5. При сбое проверьте журнал и `systemctl --user status turimper-nemo75`. Клиент обращается к `control.sock` в каталоге состояния. Сетевой порт не открывается.

```bash
./turimper ask nano "Сколько будет 7 × 8? Ответь числом." --limit 512
./turimper ask nano - --limit 4096 --refresh < document.txt
./turimper ask nano - --limit 4096 --reuse < document.txt
```

Для последних двух команд подготовьте UTF-8 файл с документом и вопросом. При резерве 4096 на ответ вход вместе с шаблоном Tekken может занимать до 520 192 токенов. Лимит включает рассуждения, служебные ID и видимый ответ. Если `finish=length` и `visible_tokens=0`, оставьте больше места на вывод. Команда возвращает результат целиком. Внутренний `ttft_ms` измеряет время до первого ID, который может оказаться служебным.

## 5. Сравнить MTP и кэш

```bash
prompt='Вычисли 123 × 456 и коротко объясни вычисление.'
./turimper ask nano "$prompt" --limit 512 --refresh --mtp-depth 0
for k in 1 2 3 4 5; do
  ./turimper ask nano "$prompt" --limit 512 --reuse --mtp-policy cost --mtp-depth "$k"
done
```

Сначала идёт прямой greedy с пустым префиксом. Затем меняется **верхняя граница** предложений на тех же входных ID. Сверяйте `sha256` и `output_tokens` с прямым проходом. Проверьте `cached`, `decode_tps`, `mtp_acceptance_pct`, `mtp_tokens_per_window` и `mtp_window_ms`. Короткий ответ годится для проверки, для оценки скорости используйте [серию с несколькими заданиями](experiments/boost/README.md#воспроизведение). Параметр `--mtp-profile` добавляет инструментирование, замеряйте его отдельно.

* `--refresh` вычисляет вход заново и сохраняет префикс. `--reuse` использует доступную часть последнего сохранённого входа. Для точного повтора сохраните и текст, и значение `--effort`. Ответ сам к истории не добавляется.
* Без обоих флагов префикс сбрасывается. Размещение экспертов между запросами сохраняется. `expert_hit_pct` и `prefix_reuse_pct` измеряют разные виды кэша.
* `./turimper bench nano` занимает сервис на время сверки. Дополнительный `./nemo75/env.sh nemo75/test_live.py` меняет кэш, проверяет границу 512К и может занять несколько минут.

## 6. Остановить или сменить профиль

```bash
./turimper stop nano
# При необходимости запустить с меньшим контекстом
./turimper serve nano --context 262144 --mtp-depth 5
```

Изменение размера контекста и максимальной глубины сервера требует остановки. В режиме 256К без явного задания глубины по умолчанию действуют предел 2 и политика `margin`. Для сравнения с 512К укажите при запросе `--mtp-policy cost` и нужную глубину. Чтобы вернуться к стандартному варианту, остановите процесс и выполните `./turimper serve nano`.
