# Cross-script check for candidate proposer heads, not used to fit any vocabulary.
mixed={
'decode_log':'In English, summarize "Import 0.3s, validate 0.8s, commit 4.1s, total 5.2s". Name the slow stage and its percentage, rounded to the nearest integer. One sentence.',
'rust':'Write only a short Rust function that returns the last nonempty line of &str, or None. No explanation.',
'en_pic':'Describe the object and two colors in the image in English. Use one sentence for a screen reader.',
'headers':'Convert the following header values to a one-line JSON object with lowercase keys. X-Job: sample-12, X-Phase: READY, X-Total: 8. Only JSON. Use a number for X-Total.',
'es_text':'Escribe una frase corta y amable para informar de que el envío se ha pospuesto al viernes. Solo la frase en español.',
'de_pic':'Beschreibe das Bild mit einem kurzen deutschen Satz. Kein Zusatztext.',
'zh_msg':'请用简体中文写一条仓库通知，说明明天早上九点到十一点无法收货。只写一行。',
'byte':'What is the UTF-8 byte length of «Aя🌿» excluding the quotation marks? Answer as a sum and the total.',
'bilingual':'Переведи на русский только то, что после ключей в JSON. Сохрани ключи, регистр ID и пробел в числе. {"status":"Retry scheduled","message":"Order A17 ships on Friday","amount":"4 400 RUB"}. Ответь только JSON.',
'commit':'По-английски напиши короткий заголовок git-коммита для исправления потери завершающего слеша при нормализации пути. Начни с fix(router).',
'regexurl':'В регулярном выражении ^/api/items/[0-9]+$ сделай необязательный слеш в конце. Покажи только итоговое выражение в обратных кавычках.',
'namecase':'Из строки «log_HTTP_session_id» сделай lowerCamelCase и PascalCase. Аббревиатуру HTTP обрабатывай как обычное слово. В ответе только два значения.',
}
