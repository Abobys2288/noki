# NokiChat — Android 6 / Nokia 2720 Flip

Pure Java + C99/JNI, без AndroidX, Kotlin, Compose и ML-фреймворков.
Экран 240x320, управление только D-pad, софт-клавиши и T9.

## Сборка

Требования:

- JDK 17
- Android SDK: platform 34, build-tools 34.0.0
- NDK `21.4.7075529`
- CMake `3.22.1`
- Gradle wrapper 8.9, AGP 8.7.3

```powershell
cd android
$env:JAVA_HOME='C:\Program Files\Eclipse Adoptium\jdk-17.0.16.8-hotspot'
$env:ANDROID_HOME='C:\Android SDK'
.\gradlew.bat assembleDebug
```

APK:

```
android/app/build/outputs/apk/debug/app-debug.apk
```

Установка:

```powershell
adb install -r app\build\outputs\apk\debug\app-debug.apk
```

## Модель

Основной путь — внешний файл приложения, разрешения не нужны:

```powershell
adb shell mkdir -p /sdcard/Android/data/com.particle.nokiachat/files
adb push ..\export\out\noki-26m.bin /sdcard/Android/data/com.particle.nokiachat/files/noki-26m.bin
```

Или скриптом:

```powershell
.\tools\push_model.ps1 -Model ..\export\out\noki-26m.bin
```

Запасной путь — `/sdcard/nokiachat/noki-26m.bin`, требует runtime-разрешение
`READ_EXTERNAL_STORAGE` (Android 6):

```powershell
.\tools\push_model.ps1 -Model ..\export\out\noki-26m.bin -Fallback
```

Модель не входит в APK, поэтому обновляется через `adb push` без пересборки.

## Управление

| Кнопка | Действие |
|---|---|
| D-pad ↑ / ↓ | скролл истории |
| D-pad Center, Enter, Numpad Enter | отправить |
| Левая софт-клавиша / MENU | сброс контекста |
| Правая софт-клавиша | отмена генерации; вне генерации — backspace |
| BACK | отмена генерации; иначе backspace при непустом вводе, иначе выход |
| DEL / Forward Del | удалить символ |
| 2–9 | T9 мультитап (RU/EN) |
| 0 | пробел (в раскладке 123 — цифра 0) |
| 1 | пунктуация в RU/EN |
| * | символы |
| # | переключение раскладки АБВ → abc → 123 |

T9-раскладки: кириллица, латиница, цифры/знаки. Мультитап-таймаут 850 мс.
Поле ввода ограничено 180 символами; история — 80 сообщений.

## Память и производительность

В манифесте:

- `android:hardwareAccelerated="false"` (и на application, и на activity);
- `android:largeHeap="false"`.

RSS/HWM читаются из `/proc/self/status` и показываются в шапке
(`RSS xx/yyM`), а также пишутся в logcat с тегом `NokiMem`.

Замер на реальном Nokia 2720 Flip (Android 6, armeabi-v7a):

| Состояние | VmRSS | VmHWM |
|---|---:|---:|
| Activity создана, модель ещё нет | ~30.0 MiB | ~30.0 MiB |
| Модель 26M загружена (mmap) | ~32.0 MiB | ~32.0 MiB |
| После ответа на 96 токенов | ~49.2 MiB | ~49.8 MiB |

Генерация на 2 потоках: около **11 ток/с** на 96 токенах (debug-сборка,
полный 26M `.bin`, A7 1.1 GHz).

## ARM NEON test

CMake содержит отдельную консольную цель `test_kernels`. Она не входит в APK.

```powershell
.\tools\build_arm_test.ps1
```

Скрипт собирает `test_kernels` под `armeabi-v7a` с
`ANDROID_ARM_NEON=TRUE`, `-mfpu=neon`, `-mfloat-abi=softfp` (никакого hard-float),
заливает в `/data/local/tmp/test_kernels` и запускает через adb.

На устройстве проверяются:

- раскладка Q4_0: low nibbles → `xq[0..15]`, high nibbles → `xq[16..31]`;
- NEON dot против скалярного эталона;
- Q8_0 dot;
- fp16 conversion;
- Q8 activation quantization и matmul rows.

## JNI и UTF-8

`jni_bridge.c` конвертирует Java UTF-16 → стандартный UTF-8 вручную
(суррогатные пары → 4 байта, одиночные суррогаты → U+FFFD).
Стриминг идёт в Java как `byte[]`; Java делает
`new String(bytes, StandardCharsets.UTF_8)`.
`NewStringUTF` не используется, потому что 4-байтовые эмодзи в modified UTF-8
недопустимы.

Отмена реализована атомарным флагом в C (`__atomic_store_n`/`__atomic_load_n`)
и JNI-методом `nativeCancel`. Правая софт-клавиша и BACK во время ответа
прерывают генерацию, после чего в историю дописывается `<|eos|>`.
