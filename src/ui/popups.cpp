#include "Geode/utils/general.hpp"
#include <popups.hpp>

using namespace svg;
using namespace geode::prelude;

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

    auto h1 = Label::create("Import SVG", "goldFont.fnt");
    h1->setScale(1.25f);
    h1->setPosition(275.f, 282.f);
    this->addChild(h1);

    auto LayerText = Label::create("Layer", "bigFont.fnt");
    LayerText->setPosition({240.f, 180.f});
    LayerText->setScale(0.975f);
    this->addChild(LayerText);

    auto LayerInput = TextInput::create(50, "", "bigFont.fnt");
    LayerInput->setString("0");
    LayerInput->setCommonFilter(CommonFilter::Int);
    LayerInput->setNumericMode(true);
    LayerInput->setPosition({330.f, 175.f});
    LayerInput->setScale(0.7f);
    this->m_layerInput = LayerInput;
    LayerInput->setCallback([this](std::string const& text) {
        onLayerInput(m_layerInput);
    });
    LayerInput->setFocusCallback([this, LayerInput](TextInput::FocusState const& state){
	onLayerFocusChange(LayerInput, state);
    });
    this->addChild(LayerInput);

    auto Warning = Label::create("Complex SVGs can take a while to convert!", "bigFont.fnt");
    Warning->setPosition({280.f, 100.f});
    Warning->setScale(0.35f);
    Warning->setColor({255, 200, 0});
    this->addChild(Warning);

    return true;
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
