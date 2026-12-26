#include "Geode/utils/general.hpp"
#include <popups.hpp>

using namespace svg;
using namespace geode::prelude;

namespace {

constexpr std::array<const char*, 3> QUALITY_PRESETS = {"fast", "medium", "high"};

// `this` space has the popup centered around x = 275 (the title's x)
constexpr float CENTER_X = 275.f;

} // namespace

ImportPopup* ImportPopup::create(Parser parser, Renderer renderer){
    auto ret = new ImportPopup;
    if (ret && ret->init(parser, renderer)) {
        ret->autorelease();
        return ret;
    }
    CC_SAFE_DELETE(ret);
    return nullptr;
}

bool ImportPopup::init(Parser parser, Renderer renderer) {
    if (!Popup::init(370.f, 300.f, "GJ_square05.png"))
        return false;

    m_bgSprite->setColor({ 35, 15, 125 });
    m_parser = parser;
    m_renderer = renderer;

    m_renderer.config.layer = 0;

    auto menu = CCMenu::create();
    menu->setPosition({0.f, 0.f});
    menu->setID("import-menu"_spr);
    this->addChild(menu);

    auto h1 = Label::create("Import SVG", "goldFont.fnt");
    h1->setScale(1.25f);
    h1->setPosition(CENTER_X, 282.f);
    h1->setID("import-title"_spr);
    this->addChild(h1);

    auto strokeText = Label::create("Ignore stroke", "bigFont.fnt");
    strokeText->setPosition({CENTER_X - 45.f, 240.f});
    strokeText->setScale(0.7f);
    strokeText->setID("stroke-label"_spr);
    this->addChild(strokeText);

    auto strokeToggle = CCMenuItemExt::createTogglerWithStandardSprites(0.8f, [this](CCMenuItemToggler* toggle) {
        m_parser.config.ignoreStroke = toggle->isToggled();
    });
    strokeToggle->setPosition({CENTER_X + 75.f, 240.f});
    strokeToggle->setID("stroke-toggle"_spr);
    menu->addChild(strokeToggle);

    auto qualityText = Label::create("Quality", "bigFont.fnt");
    qualityText->setPosition({CENTER_X - 35.f, 180.f});
    qualityText->setScale(0.9f);
    qualityText->setID("quality-label"_spr);
    this->addChild(qualityText);

    auto arrowLeft = CCSprite::createWithSpriteFrameName("GJ_arrow_01_001.png");
    arrowLeft->setFlipX(true);
    auto leftBtn = CCMenuItemExt::createSpriteExtra(arrowLeft, [this](auto) { cycleQuality(-1); });
    leftBtn->setPosition({CENTER_X + 30.f, 180.f});
    leftBtn->setID("quality-left"_spr);
    menu->addChild(leftBtn);

    auto qualityLabel = Label::create("Fast", "bigFont.fnt");
    qualityLabel->setPosition({CENTER_X + 80.f, 178.f});
    qualityLabel->setScale(0.55f);
    qualityLabel->setID("quality-value"_spr);
    this->addChild(qualityLabel);
    m_qualityLabel = qualityLabel;

    auto arrowRight = CCSprite::createWithSpriteFrameName("GJ_arrow_01_001.png");
    auto rightBtn = CCMenuItemExt::createSpriteExtra(arrowRight, [this](auto) { cycleQuality(1); });
    rightBtn->setPosition({CENTER_X + 130.f, 180.f});
    rightBtn->setID("quality-right"_spr);
    menu->addChild(rightBtn);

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

    return true;
}

void ImportPopup::cycleQuality(int direction) {
    int index = 0;
    for (int i = 0; i < (int)QUALITY_PRESETS.size(); i++) {
        if (m_renderer.config.qualityPreset == QUALITY_PRESETS[i]) {
            index = i;
            break;
        }
    }
    index = (index + direction + (int)QUALITY_PRESETS.size()) % (int)QUALITY_PRESETS.size();
    m_renderer.config.qualityPreset = QUALITY_PRESETS[index];

    std::string display = QUALITY_PRESETS[index];
    display[0] = (char)std::toupper(display[0]);
    if (m_qualityLabel) m_qualityLabel->setString(display.c_str());
}

void ImportPopup::onLayerInput(CCObject* sender){
    if (!sender || sender != m_layerInput) return;

    auto res = utils::numFromString<short>(m_layerInput->getString());
    if (res.isErr()) return;
    short value = res.unwrap();

    m_renderer.config.layer = value;
}

void ImportPopup::onLayerFocusChange(CCObject* sender, TextInput::FocusState const& state)  {
    if (!sender || sender != m_layerInput || state == TextInput::FocusState::Focused) return;

    m_layerInput->setString(utils::numToString(m_renderer.config.layer));
}

ImportPopup::CloseEvent ImportPopup::getListenForClose() {
    return this->listenForClose();
}

std::pair<Parser, Renderer> ImportPopup::getSettings(){
    return {m_parser, m_renderer};
}
