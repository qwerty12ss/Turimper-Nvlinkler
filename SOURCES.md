# Откуда взяты компоненты

## Что нужно для сборки

| Репозиторий | Версия и роль |
|---|---|
| [weicj/vLLM-2080Ti-Definitive](https://github.com/weicj/vLLM-2080Ti-Definitive/tree/df0bb7e27527f9bd8116c70306cd67fc677e7bbc) | v0.3.5-post4. Основа для SM75, [патчи Qwen4](https://github.com/weicj/vLLM-2080Ti-Definitive/tree/df0bb7e27527f9bd8116c70306cd67fc677e7bbc/docker/sm75/qwen4), [paged QSA и WMMA из обсуждения №279](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/279), интеграция DFlash2 и Humming. Всё это уже в образе. |
| [vllm-project/vllm](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca) | 0.34.0 внутри weicj. Планировщик, API, TP, CUDA Graph, Qwen4. Версия указана в [PROJECT_RELEASE.env](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/df0bb7e27527f9bd8116c70306cd67fc677e7bbc/PROJECT_RELEASE.env). Патч рассчитан на файлы после изменений weicj. |
| [vllm-project/humming](https://github.com/vllm-project/humming/releases/tag/v0.1.20) | humming-kernels 0.1.20 из образа. FP8 MoE с FP16-активациями и накоплением FP32. |
| [QwenLM/FlashQLA](https://github.com/QwenLM/FlashQLA) и [weicj/FlashQLA-SM70-SM75](https://github.com/weicj/FlashQLA-SM70-SM75) | Gated DeltaNet, путь префила `flashqla_legacy`. Версия зафиксирована [образом weicj](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/df0bb7e27527f9bd8116c70306cd67fc677e7bbc/docker/sm75/Dockerfile). |
| [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention) | Копия в дереве [vLLM](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/third_party/flash_linear_attention). В патче изменён выбор состояния по родителю ветви. |
| [sfumato-ai/seppia](https://github.com/sfumato-ai/seppia/tree/2582038be933811be79ea593e87638ebe423ecee) | Для LRU действительно компилируется [cache.cu](https://github.com/sfumato-ai/seppia/blob/2582038be933811be79ea593e87638ebe423ecee/src/kernels/moe/cache.cu). Скрипт скачивает файл, нужные заголовки и лицензию, проверяет [SHA-256](seppia.sha256) и собирает с [bridge.cu](bridge.cu). |
| [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/4d35041fcd017a5608bd83bb65388757919d029c) | Основная FP8-модель, PLE, визуальный энкодер, процессор и токенизатор. [Контрольные суммы](target.sha256). |
| [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8) | Отдельный драфтер. [Контрольные суммы](draft.sha256). |

## Алгоритмы, адаптированные для TP2

* [Seppia №107](https://github.com/sfumato-ai/seppia/commit/c1b65fb8719cc9804b22e447c3064dca1650e792). По [кооперативному GQA](https://github.com/sfumato-ai/seppia/blob/c1b65fb8719cc9804b22e447c3064dca1650e792/src/kernels/attn/gqa_decode.cu) написано [ядро SM75](coop75.cu). Четыре варпа обрабатывают по 64 из 256 признаков с учётом страниц vLLM. Адресация длинного KV использует 64-битные смещения.
* [Проверка дерева DFlash2 в Seppia](https://github.com/sfumato-ai/seppia/blob/c1b65fb8719cc9804b22e447c3064dca1650e792/src/models/common/dflash2_kernels.cu) и [описание дерева](https://github.com/sfumato-ai/seppia/blob/c1b65fb8719cc9804b22e447c3064dca1650e792/src/kernels/common/tree_spec.h). В [tree75.cu](tree75.cu) и [wide.py](wide.py) используются корень и семь предложений, до 16 кандидатов для выбора продолжения. Учёт предков в GDN, PLE, QSA, RoPE и фиксация выбранного пути встроены в [vllm.patch](vllm.patch).
* [chenwainuo/qwen4_fast, Wave 25](https://github.com/chenwainuo/qwen4_fast/commit/18fec7598061e2eb8ce66568b2d4be217e85ed14). Для драфтера TP2 оставлены ID из диапазонов [0, 98304) и [147456, 248320). Основная модель проверяет полный словарь. Влияние на принятие зависит от языка. Движок qwen4_fast и его поиск по суффиксам для запуска не нужны.

## Что добавлено в этом репозитории

[Пул FP8](rev2/cache_pool.py) общий для двух фаз. На префиле [prepool.py](prepool.py) использует временное место в проекции словаря через [borrow.py](borrow.py). Проекция возвращается перед первым выбором токена. [transfer.py](transfer.py) переставляет подходящие строки в LRU для декода. На промахе нужные веса подгружаются из RAM. Число слотов ограничивает резидентность, все 40 слоёв участвуют в вычислении. [Профили](profiles) содержат только размеры и индексы для начальной раскладки. Во время декода LRU меняется по реальным обращениям.

В [патче](vllm.patch) также находятся точки подключения индекса [префила](prefill_sm75.cu) и [декода](index_sm75.cu), TP-селектора и аудита. [launch.py](launch.py) задаёт фиксированные параметры. [run.py](run.py) сверяет длину, метрики и результаты на обоих рангах.

## Условия сторонних проектов

Базовые файлы vLLM и weicj сохраняют исходные уведомления. Изменённые файлы помечены в патче. [Apache 2.0](LICENSE.vllm) относится к соответствующим компонентам vLLM. Для FlashQLA и Flash Linear Attention действуют их условия MIT, см. [лицензию в weicj](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/df0bb7e27527f9bd8116c70306cd67fc677e7bbc/docker/sm75/flashqla-LICENSE) и [лицензию в vLLM](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/third_party/flash_linear_attention/LICENSE).

Seppia распространяется по [BUSL-1.1](https://github.com/sfumato-ai/seppia/blob/2582038be933811be79ea593e87638ebe423ecee/LICENSE). Перед использованием проверьте условия, включая Additional Use Grant. Локальная копия лицензии после сборки находится в `.build/seppia/LICENSE`. Веса скачиваются отдельно согласно условиям их авторов. Лицензии сторонних компонентов этим рецептом не меняются.

## Смешанная сборка D на SM75

* [RadixArk Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/7d83fac3c8f038eebf69d6373e332853fb5001a7) даёт готовые веса и шкалы для 3 072 экспертов. См. [карту и отбор](mixed75/EXPERTS.md). Основа Qwen FP8 и DFlash2 совпадают с версиями выше.
* Из vLLM в образе weicj используются укладка Marlin через `prepare_nvfp4_moe_layer_for_marlin`, `fused_marlin_moe` и отдельная `silu_and_mul`. Сохраняются Humming FP8, Seppia LRU и проверка ветвей основной моделью. Реализация GDN в [gdn_conv.py](mixed75/engine/gdn_conv.py) адаптирована из ветки vLLM / Flash Linear Attention. Уведомления авторов сохранены.
* [CUDA для D](mixed75/kernels) содержит специализации смешанных W13/W2, подготовку маршрутов, сборку кандидатов TP2 и проверку K7. [Наложение D](mixed75/overlay.patch) применяется к уже подготовленной SM75-копии vLLM. Сборка SM86 использует отдельный код.
* Отбор блоков QSA для K7 взят из [Seppia 15e2794](https://github.com/sfumato-ai/seppia/blob/15e2794/src/kernels/attn/qsa_indexer.cu). [Адаптация для SM75](mixed75/kernels/fast.cu) и [лицензия правообладателя](mixed75/kernels/SEPPiA-LICENSE). Выбран путь для 8 позиций, 512 блоков и 16 разделов. Для остальных форм используется штатный отбор.

## H5 + APC на SM75

* [Исходное ядро QSA из weicj, df0bb7e](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/df0bb7e27527f9bd8116c70306cd67fc677e7bbc/docker/sm75/qwen4/qsa_sm75_paged.cu) и [патч H5](mixed75/h/h5/h5.patch). Перед применением сверяются [контрольные суммы](mixed75/h/h5/sources.sha256). Для префила FP8 изменены порядок обращений к банкам shared memory, распаковка пар байтов и повторное использование адресов K/V.
* [Локальная подготовка маршрутов K7](mixed75/h/h5/route75.cu) объединяет подготовку ID для кэша и заданий W13/W2. Веса, отбор экспертов, кооперативный GQA и дерево верификации наследуются от D, H и H-strict.
* [Рецепт и A/B](mixed75/h/h5/README.md) и [профиль декода](mixed75/h/h5/DECODE.md) включают результаты CUDA Events, Nsight Compute и CUPTI. Для расчётов использованы [Turing Tuning Guide](https://docs.nvidia.com/cuda/archive/12.8.0/turing-tuning-guide/index.html) и [CUDA Best Practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#effective-bandwidth-calculation).

## H9 и H10 для пары SM75

* [H9](mixed75/h/h9/README.md) собирается поверх H5. [Разбор этапов H6–H9](mixed75/h/h9/ENGINEERING.md) и [профиль](mixed75/h/h9/PROFILE.md) показывают выбор графов, адресацию QSA, ядра GDN и обновление проекции драфтера.
* [H10 P7](mixed75/h/h10/qsa/README.md) использует точный отбор по гистограмме из [Seppia 15e2794](https://github.com/sfumato-ai/seppia/blob/15e2794/src/kernels/attn/qsa_indexer.cu). [Адаптация для SM75](mixed75/h/h10/qsa/selection.cuh), [обмен двух рангов](mixed75/h/h10/qsa/p7.py), [лицензия](mixed75/h/h10/qsa/SEPPiA-LICENSE).
* [H10 D3](mixed75/h/h10/draft/README.md) меняет выбор кандидатов H9 и сохраняет проверку основной моделью в [vLLM](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca) с патчами [weicj](https://github.com/weicj/vLLM-2080Ti-Definitive/tree/df0bb7e27527f9bd8116c70306cd67fc677e7bbc). [Исходники D3](mixed75/h/h10/draft/src), [лицензия vLLM](mixed75/h/h10/draft/LICENSE.vllm).
