# Foundry Local SDK'den gerekli sınıfları alıyoruz.
from foundry_local_sdk import Configuration, FoundryLocalManager


def main():
    # Uygulama ayarını oluşturuyoruz (app_name log/cache kimliği gibi kullanılır).
    config = Configuration(app_name="hello_foundry_local")

    # SDK yöneticisini başlatıyoruz (singleton).
    print("Foundry Local baslatiliyor...", flush=True)
    FoundryLocalManager.initialize(config)
    manager = FoundryLocalManager.instance

    # Donanım yürütme sağlayıcılarını indirip kaydediyoruz.
    # İlk çalıştırmada uzun sürebilir.
    print("Execution provider indiriliyor...", flush=True)

    current_ep = ""

    def on_ep_progress(ep_name: str, percent: float) -> None:
        nonlocal current_ep
        if ep_name != current_ep:
            if current_ep:
                print()
            current_ep = ep_name
        print(f"\r  {ep_name:<30} {percent:5.1f}%", end="", flush=True)

    manager.download_and_register_eps(progress_callback=on_ep_progress)
    print()

    # Model kataloğuna erişiyoruz.
    catalog = manager.catalog

    # Katalogdaki bazı modelleri yazdırarak doğru alias'ı doğruluyoruz.
    print("Katalogdan uygun model aranıyor...", flush=True)
    models = catalog.list_models()
    phi_aliases = []
    for item in models:
        alias = getattr(item, "alias", None)
        if alias and "phi" in alias.lower():
            phi_aliases.append(alias)

    if phi_aliases:
        print("Bulunan phi alias'lari:", ", ".join(phi_aliases[:10]), flush=True)
    else:
        print("Phi alias'i bulunamadi; alternatif denenecek.", flush=True)

    # Önce hedef hafif modeli deniyoruz.
    model = catalog.get_model("phi-1.5-mini")

    # Hedef model yoksa bilinen alternatiflere geçiyoruz.
    if model is None:
        print("phi-1.5-mini bulunamadi, phi-3.5-mini deneniyor...", flush=True)
        model = catalog.get_model("phi-3.5-mini")

    # Hala model yoksa kullanıcıya net hata veriyoruz.
    if model is None:
        raise RuntimeError("Model bulunamadı. Katalogdaki alias listesini kontrol et.")

    # GPU yerine CPU/generic varyantını seçmeye çalışıyoruz.
    selected_variant = None
    for variant in getattr(model, "variants", []):
        variant_id = getattr(variant, "id", "") or ""
        if "generic-cpu" in variant_id.lower():
            selected_variant = variant
            break

    if selected_variant is None:
        for variant in getattr(model, "variants", []):
            if getattr(variant, "is_cached", False):
                selected_variant = variant
                break

    if selected_variant is not None:
        print(f"Varyant secildi: {getattr(selected_variant, 'id', 'unknown')}", flush=True)
        model.select_variant(selected_variant)

    print(f"Model secildi: {model.alias}", flush=True)

    # Model diskte yoksa indiriyoruz (ilerleme yüzdesi ile birlikte).
    print("Model indiriliyor...", flush=True)
    model.download(lambda p: print(f"\rModel indiriliyor: {p:.2f}%", end="", flush=True))
    print()

    # Modeli belleğe yükleyip çalıştırıyoruz.
    print("Model yukleniyor...", flush=True)
    model.load()
    print("Model yuklendi.", flush=True)

    # Sohbet istemcisi oluşturuyoruz.
    client = model.get_chat_client()

    # Basit test promptu gönderiyoruz.
    print("Test promptu gonderiliyor...", flush=True)
    response = client.complete_chat([
        {"role": "user", "content": "Merhaba, nasılsın?"}
    ])

    # Güvenli şekilde cevap metnini alıyoruz.
    text = ""
    if response.choices and response.choices[0].message:
        text = response.choices[0].message.content or ""

    # Model çıktısını yazdırıyoruz.
    print("Model Cevabı:", text)

    # İş bitince modeli bellekten boşaltıyoruz.
    model.unload()
    print("Model bosaltildi.", flush=True)


if __name__ == "__main__":
    main()

