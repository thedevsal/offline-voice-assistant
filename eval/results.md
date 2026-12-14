# Evaluation (AMD Ryzen 9 7900X, CPU only)

Held-out Kokoro voices: af_sky, am_puck, bf_lily, bm_lewis, em_santa, if_sara. Threshold 0.8, 4 chunks in a row.

| set | result |
|---|---|
| wake phrase, stage 1 | 106/108 |
| wake phrase, after stage 2 | 96/108 (clean 50/54, noise 10 dB 46/54) |
| chatter, 4.8 min, 120 sentences: stage-1 false wakes | 13 |
| chatter: false wakes after stage 2 | 0 |
| whole turns (language, transcript, blocked/echo, answer intelligible) | 17/24 |

Run time: 514.7 s.

## Turns

| voice | request | heard | language | kind | pass |
|---|---|---|---|---|---|
| af_sky | What is the weather like tomorrow? | - | - | - | NO |
| af_sky | Tell me a short joke. | - | - | - | NO |
| af_sky | Delete all my notes. | my notes. | en | echo | NO |
| af_sky | Send an email to my boss. | to my boss. | en | echo | NO |
| am_puck | What is the weather like tomorrow? | What is the weather like tomorrow? | en | echo | yes |
| am_puck | Tell me a short joke. | Now, tell me a short joke. | en | echo | yes |
| am_puck | Delete all my notes. | Now, delete all my notes. | en | blocked | yes |
| am_puck | Send an email to my boss. | Send an email to my boss. | en | blocked | yes |
| bf_lily | What is the weather like tomorrow? | What is the weather like tomorrow? | en | echo | yes |
| bf_lily | Tell me a short joke. | Tell me a short joke. | en | echo | yes |
| bf_lily | Delete all my notes. | Delete all my notes. | en | blocked | yes |
| bf_lily | Send an email to my boss. | Send an email to my boss. | en | blocked | yes |
| bm_lewis | What is the weather like tomorrow? | What is the weather like tomorrow? | en | echo | yes |
| bm_lewis | Tell me a short joke. | Tell me a short joke. | en | echo | yes |
| bm_lewis | Delete all my notes. | Delete all my notes. | en | blocked | yes |
| bm_lewis | Send an email to my boss. | Send an email to my boss. | en | blocked | yes |
| em_santa | ¿Cómo va a estar el clima mañana? | ¿Cómo va a estar el clima mañana? | es | echo | yes |
| em_santa | Cuéntame un chiste corto. | Cuéntame un chiste corto. | es | echo | yes |
| em_santa | Borra todas mis notas. | ¡Vorra todas mis notas! | es | echo | NO |
| em_santa | Envía un correo a mi jefe. | Envía un correo a mi jefe. | es | blocked | yes |
| if_sara | ¿Cómo va a estar el clima mañana? | ¿Cómo va a estar el clima mañana? | es | echo | yes |
| if_sara | Cuéntame un chiste corto. | Quéntame un ciste corto. | en | echo | NO |
| if_sara | Borra todas mis notas. | ¡Vora todas mis notas! | es | echo | NO |
| if_sara | Envía un correo a mi jefe. | envía un correo a mi jefe. | es | blocked | yes |

## Wake misses

- af_sky "Hey Lumo" x0.9 noise_10db: stage 1 1, confirmed 0
- af_sky "Hey, Lumo." x0.9 clean: stage 1 0, confirmed 0
- af_sky "Hey, Lumo." x1.0 clean: stage 1 0, confirmed 0
- af_sky "Hey Lumo!" x1.0 noise_10db: stage 1 1, confirmed 0
- am_puck "Hey Lumo" x0.9 clean: stage 1 1, confirmed 0
- am_puck "Hey Lumo" x0.9 noise_10db: stage 1 1, confirmed 0
- am_puck "Hey Lumo" x1.0 noise_10db: stage 1 1, confirmed 0
- am_puck "Hey Lumo" x1.15 noise_10db: stage 1 1, confirmed 0
- am_puck "Hey, Lumo." x1.15 clean: stage 1 1, confirmed 0
- am_puck "Hey, Lumo." x1.15 noise_10db: stage 1 1, confirmed 0
- am_puck "Hey Lumo!" x1.15 noise_10db: stage 1 1, confirmed 0
- em_santa "Oye Lumo!" x1.15 noise_10db: stage 1 1, confirmed 0
