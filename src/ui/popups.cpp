#include <popups.hpp>

using namespace svg;
using namespace geode::prelude;

namespace {

constexpr std::array<const char*, 3> QUALITY_PRESETS = {"fast", "medium", "high"};

// `this` space has the popup centered around x = 275 (the title's x)
constexpr float CENTER_X = 275.f;

constexpr float QUALITY_MIN = 1.f;
constexpr float QUALITY_MAX = 100.f;

} // namespace

ImportPopup* ImportPopup::create(asp::fs::Path file) {
    auto ret = new ImportPopup;
    if (ret && ret->init(std::move(file))) {
        ret->autorelease();
        return ret;
    }
    CC_SAFE_DELETE(ret);
    return nullptr;
}

bool ImportPopup::init(asp::fs::Path file) {
    if (!Popup::init(370.f, 300.f, "GJ_square05.png"))
        return false;

    m_bgSprite->setColor({ 35, 15, 125 });
    m_file = std::move(file);

#ifndef GEODE_IS_WINDOWS
    // the exact engine cannot exist off windows: it is built from windows x64
    // binary artifacts, so android gets the legacy pipeline unconditionally
    m_options.backend = Backend::Legacy;
#endif

    auto menu = CCMenu::create();
    menu->setPosition({0.f, 0.f});
    menu->setID("import-menu"_spr);
    this->addChild(menu);

    auto h1 = Label::create("Import SVG", "goldFont.fnt");
    h1->setScale(1.25f);
    h1->setPosition(CENTER_X, 282.f);
    h1->setID("import-title"_spr);
    this->addChild(h1);

    // ---- ignore stroke (shared row) ----

    auto strokeText = Label::create("Ignore stroke", "bigFont.fnt");
    strokeText->setPosition({CENTER_X - 45.f, 245.f});
    strokeText->setScale(0.7f);
    strokeText->setID("stroke-label"_spr);
    this->addChild(strokeText);

    auto strokeToggle = CCMenuItemExt::createTogglerWithStandardSprites(0.8f, [this](CCMenuItemToggler* toggle) {
        m_options.ignoreStroke = toggle->isToggled();
    });
    strokeToggle->setPosition({CENTER_X + 75.f, 245.f});
    strokeToggle->setID("stroke-toggle"_spr);
    menu->addChild(strokeToggle);

#ifdef GEODE_IS_WINDOWS
    // ---- engine backend cycler ----

    auto backendText = Label::create("Engine", "bigFont.fnt");
    backendText->setPosition({CENTER_X - 35.f, 205.f});
    backendText->setScale(0.9f);
    backendText->setID("backend-label"_spr);
    this->addChild(backendText);

    auto backArrowL = CCSprite::createWithSpriteFrameName("GJ_arrow_01_001.png");
    backArrowL->setFlipX(true);
    auto backLeft = CCMenuItemExt::createSpriteExtra(backArrowL, [this](auto) { cycleBackend(-1); });
    backLeft->setPosition({CENTER_X + 30.f, 205.f});
    backLeft->setID("backend-left"_spr);
    menu->addChild(backLeft);

    auto backendLabel = Label::create("Exact", "bigFont.fnt");
    backendLabel->setPosition({CENTER_X + 80.f, 203.f});
    backendLabel->setScale(0.55f);
    backendLabel->setID("backend-value"_spr);
    this->addChild(backendLabel);
    m_backendLabel = backendLabel;

    auto backArrowR = CCSprite::createWithSpriteFrameName("GJ_arrow_01_001.png");
    auto backRight = CCMenuItemExt::createSpriteExtra(backArrowR, [this](auto) { cycleBackend(1); });
    backRight->setPosition({CENTER_X + 130.f, 205.f});
    backRight->setID("backend-right"_spr);
    menu->addChild(backRight);
#endif

    // ---- quality row ----

    auto qualityText = Label::create("Quality", "bigFont.fnt");
    qualityText->setPosition({CENTER_X - 35.f, 165.f});
    qualityText->setScale(0.9f);
    qualityText->setID("quality-label"_spr);
    this->addChild(qualityText);

    // exact mode: preset cycler
    auto arrowLeft = CCSprite::createWithSpriteFrameName("GJ_arrow_01_001.png");
    arrowLeft->setFlipX(true);
    auto leftBtn = CCMenuItemExt::createSpriteExtra(arrowLeft, [this](auto) { cycleQualityPreset(-1); });
    leftBtn->setPosition({CENTER_X + 30.f, 165.f});
    leftBtn->setID("quality-left"_spr);
    menu->addChild(leftBtn);

    auto presetLabel = Label::create("Fast", "bigFont.fnt");
    presetLabel->setPosition({CENTER_X + 80.f, 163.f});
    presetLabel->setScale(0.55f);
    presetLabel->setID("quality-preset-value"_spr);
    this->addChild(presetLabel);
    m_qualityPresetLabel = presetLabel;

    auto arrowRight = CCSprite::createWithSpriteFrameName("GJ_arrow_01_001.png");
    auto rightBtn = CCMenuItemExt::createSpriteExtra(arrowRight, [this](auto) { cycleQualityPreset(1); });
    rightBtn->setPosition({CENTER_X + 130.f, 165.f});
    rightBtn->setID("quality-right"_spr);
    menu->addChild(rightBtn);

    m_exactQualityNodes = {leftBtn, presetLabel, rightBtn};

    // legacy mode: 1-100 slider + numeric input, like the original mod
    auto slider = SliderNode::create([this](SliderNode*, float value) {
        updateLegacyQuality(
            QUALITY_MIN + value * (QUALITY_MAX - QUALITY_MIN),
            false,
            true
        );
    });
    slider->setPosition({CENTER_X + 45.f, 165.f});
    slider->setScale(0.8f);
    slider->setID("quality-slider"_spr);
    slider->setValue((m_options.legacyQuality - QUALITY_MIN) / (QUALITY_MAX - QUALITY_MIN));
    menu->addChild(slider);
    m_qualitySlider = slider;

    auto qualityInput = TextInput::create(40, "", "bigFont.fnt");
    qualityInput->setString(std::to_string((int)m_options.legacyQuality));
    qualityInput->setCommonFilter(CommonFilter::Int);
    qualityInput->setNumericMode(true);
    qualityInput->setPosition({CENTER_X + 130.f, 165.f});
    qualityInput->setScale(0.6f);
    qualityInput->setID("quality-input"_spr);
    m_qualityInput = qualityInput;
    qualityInput->setCallback([this](std::string const& text) {
        auto res = utils::numFromString<float>(text);
        if (res.isErr()) return;
        updateLegacyQuality(res.unwrap(), true, false);
    });
    qualityInput->setFocusCallback([this](TextInput::FocusState const& state) {
        if (state != TextInput::FocusState::Focused) {
            m_qualityInput->setString(std::to_string((int)m_options.legacyQuality));
        }
    });
    this->addChild(qualityInput);

    m_legacyQualityNodes = {slider, qualityInput};

    // ---- layer row (shared) ----

    auto layerText = Label::create("Layer", "bigFont.fnt");
    layerText->setPosition({CENTER_X - 35.f, 115.f});
    layerText->setScale(0.975f);
    layerText->setID("layer-label"_spr);
    this->addChild(layerText);

    auto layerInput = TextInput::create(50, "", "bigFont.fnt");
    layerInput->setString("0");
    layerInput->setCommonFilter(CommonFilter::Int);
    layerInput->setNumericMode(true);
    layerInput->setPosition({CENTER_X + 55.f, 110.f});
    layerInput->setScale(0.7f);
    layerInput->setID("layer-input"_spr);
    m_layerInput = layerInput;
    layerInput->setCallback([this](std::string const& text) {
        onLayerInput(m_layerInput);
    });
    layerInput->setFocusCallback([this, layerInput](TextInput::FocusState const& state){
        onLayerFocusChange(layerInput, state);
    });
    this->addChild(layerInput);

    auto warning = Label::create("Complex SVGs can take a while to convert!", "bigFont.fnt");
    warning->setPosition({CENTER_X + 5.f, 70.f});
    warning->setScale(0.35f);
    warning->setColor({255, 200, 0});
    warning->setID("import-warning"_spr);
    this->addChild(warning);

    applyBackendVisibility();

    return true;
}

void ImportPopup::updateLegacyQuality(float value, bool updateSlider, bool updateInput) {
    m_options.legacyQuality = std::clamp(value, QUALITY_MIN, QUALITY_MAX);

    if (updateSlider && m_qualitySlider) {
        m_qualitySlider->setValue((m_options.legacyQuality - QUALITY_MIN) / (QUALITY_MAX - QUALITY_MIN));
    }
    if (updateInput && m_qualityInput) {
        m_qualityInput->setString(std::to_string((int)m_options.legacyQuality));
    }
}

void ImportPopup::cycleBackend(int direction) {
    m_options.backend = (m_options.backend == Backend::Exact) ? Backend::Legacy : Backend::Exact;

    if (m_backendLabel) {
        m_backendLabel->setString(m_options.backend == Backend::Exact ? "Exact" : "Legacy");
    }
    applyBackendVisibility();
}

void ImportPopup::applyBackendVisibility() {
    bool exact = m_options.backend == Backend::Exact;
    for (auto node : m_exactQualityNodes) node->setVisible(exact);
    for (auto node : m_legacyQualityNodes) node->setVisible(!exact);
}

void ImportPopup::cycleQualityPreset(int direction) {
    int index = 0;
    for (int i = 0; i < (int)QUALITY_PRESETS.size(); i++) {
        if (m_options.qualityPreset == QUALITY_PRESETS[i]) {
            index = i;
            break;
        }
    }
    index = (index + direction + (int)QUALITY_PRESETS.size()) % (int)QUALITY_PRESETS.size();
    m_options.qualityPreset = QUALITY_PRESETS[index];

    std::string display = QUALITY_PRESETS[index];
    display[0] = (char)std::toupper(display[0]);
    if (m_qualityPresetLabel) m_qualityPresetLabel->setString(display.c_str());
}

void ImportPopup::onLayerInput(CCObject* sender){
    if (!sender || sender != m_layerInput) return;

    auto res = utils::numFromString<short>(m_layerInput->getString());
    if (res.isErr()) return;

    m_options.layer = res.unwrap();
}

void ImportPopup::onLayerFocusChange(CCObject* sender, TextInput::FocusState const& state)  {
    if (!sender || sender != m_layerInput || state == TextInput::FocusState::Focused) return;

    m_layerInput->setString(utils::numToString(m_options.layer));
}

ImportPopup::CloseEvent ImportPopup::getListenForClose() {
    return this->listenForClose();
}

ConvertOptions ImportPopup::getOptions(){
    return m_options;
}

asp::fs::Path ImportPopup::getFile(){
    return m_file;
}
