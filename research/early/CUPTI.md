# Профиль CUDA-ядер по фазам запроса

Коллектор подключается только к процессу с именем исполняемого файла `llama-server`. Сбор идёт через CUDA 13 CUPTI Activity API. Срезы выделяются по временным меткам CUDA на обеих картах. Для префилла выбирайте несколько последовательных батчей на одной глубине по журналу сервера. Для декода включайте фазу после первого полученного токена, оставляйте 64–192 следующих токена, записывайте число токенов отдельно. Для сравнения kernel activity с обычной скоростью нужен контроль с выключенным коллектором.

```bash
perf_dir=reports/qwen4-35b-sm75-tp2-20261204/performance
cupti=/opt/vllm-2080ti/venv/lib/python3.12/site-packages/nvidia/cu13
g++ -std=c++17 -O2 -fPIC -shared -pthread -Wall -Wextra -Werror \
  -I"$cupti/include" "$perf_dir/cupti_phase.cpp" \
  -L"$cupti/lib" -Wl,-rpath,"$cupti/lib" -Wl,-z,defs -l:libcupti.so.13 \
  -o /tmp/qwen4-native-cupti.so
export QWEN4_CUPTI_DIR="$(mktemp -d /tmp/qwen4-trace.XXXXXX)"
export QWEN4_CUPTI_CONTROL="$QWEN4_CUPTI_DIR/control"
LD_PRELOAD=/tmp/qwen4-native-cupti.so \
  reports/qwen4-35b-sm75-tp2-20261204/launch_tp2.sh --ctx 524288 --seconds 1800
```

Из процесса, который управляет запросами, записать имя фазы в control и дождаться файла `NAME.ready`. При ошибке CUPTI появится `NAME.error`. Символы имени — английские буквы, цифры, `_`, `-`. Фазы имеют уникальные имена. Удаление control или запись нового имени завершает текущую фазу. Рабочий источник меток — `cuptiGetTimestamp`. Наблюдатель опрашивает control каждые 10 мс. Завершать фазу и дожидаться `NAME.tsv` нужно до остановки процесса.

```bash
printf '%s\n' tg64k > "$QWEN4_CUPTI_CONTROL"
# Во время этой части запроса отслеживать число выходных токенов.
rm "$QWEN4_CUPTI_CONTROL"
# После появления tg64k.tsv:
python3 "$perf_dir/summarize_cupti.py" "$QWEN4_CUPTI_DIR/tg64k.tsv"
```

Заголовок TSV хранит фактический интервал, статусы disable/flush, количество отброшенных и повреждённых событий. Для каждой комбинации имени, устройства, стрима, grid и block сохранены сумма времени, число вызовов, максимум и число запусков в CUDA Graph. События, пересекающие начало или конец интервала, пропускаются. `pct_device_sum` — доля суммы времени ядер конкретной карты. Перекрывающиеся вызовы разных CUDA streams могут увеличить эту сумму относительно wall time. Межкарточные копии вне CUDA kernels и простои CPU требуют отдельной CUDA API/memcpy timeline. Исходный sFNX-прелоад ожидает протокол `T`/`DONE`. У нового коллектора переключение независимо от потока вывода llama-server.
