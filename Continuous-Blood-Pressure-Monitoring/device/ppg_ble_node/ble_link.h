/* ============================================================================
 * ble_link.h -- the clip's Bluetooth service, for both ESP32 Arduino cores.
 *
 * esp32 core 4.0 replaced the BLE library (BLEDevice.h -> BLE.h, handles and
 * lambdas instead of pointers and callback classes). Everything Bluetooth in
 * this sketch goes through the six functions below, implemented once for
 * core 4.x and once for 3.x, so the rest of the firmware is identical on both.
 * Compiled against esp32 3.3.13 and 4.0.0.
 *
 * The service and its four characteristics are described in protocol.h.
 * ==========================================================================*/
#pragma once
#include <Arduino.h>
#include "esp_arduino_version.h"
#include "protocol.h"

namespace blelink {

using WriteFn = void (*)(const uint8_t* data, size_t len);

enum SendResult { SENT = 0, BUSY = 1, NOT_LISTENING = 2 };

static volatile bool g_connected = false, g_evConnect = false, g_evDisconnect = false;
static volatile uint16_t g_conn = 0;
static WriteFn g_onControl = nullptr;

inline bool connected() { return g_connected; }
inline bool takeConnectEvent() { bool e = g_evConnect; g_evConnect = false; return e; }
inline bool takeDisconnectEvent() { bool e = g_evDisconnect; g_evDisconnect = false; return e; }

}  // namespace blelink

#if ESP_ARDUINO_VERSION_MAJOR >= 4
// ============================================================================
//  esp32 core 4.x: BLE.h
// ============================================================================
#include <BLE.h>

namespace blelink {

static BLEServer g_server;
static BLECharacteristic g_status, g_data, g_control, g_info;

inline bool begin(const char* name, WriteFn onControl) {
  g_onControl = onControl;
  static const BLEUUID SVC(PPG_SERVICE_UUID), ST(PPG_STATUS_UUID), DA(PPG_DATA_UUID),
                       CT(PPG_CONTROL_UUID), IN(PPG_INFO_UUID);
  if (!BLE.begin(name)) return false;
  BLE.setMTU(247);                       // the phone may negotiate lower; we adapt
  g_server = BLE.createServer();
  g_server.onConnect([](BLEServer&, const BLEConnInfo& c) {
    g_conn = c.getHandle(); g_connected = true; g_evConnect = true;
  });
  g_server.onDisconnect([](BLEServer&, const BLEConnInfo&, uint8_t) {
    g_connected = false; g_evDisconnect = true;
  });
  g_server.advertiseOnDisconnect(true);
  BLEService svc = g_server.createService(SVC);
  g_status = svc.createCharacteristic(ST, BLEProperty::Read | BLEProperty::Notify,
                                      BLEPermission::ReadOpen);
  g_data = svc.createCharacteristic(DA, BLEProperty::Notify, BLEPermission::None);
  g_control = svc.createCharacteristic(CT, BLEProperty::Write | BLEProperty::WriteNR,
                                       BLEPermission::WriteOpen);
  g_info = svc.createCharacteristic(IN, BLEProperty::Read, BLEPermission::ReadOpen);
  g_control.onWrite([](BLECharacteristic& c, const BLEConnInfo&) {   // BLE task
    size_t n = 0;
    const uint8_t* d = c.getValue(&n);
    if (g_onControl && d && n) g_onControl(d, n);
  });
  if (!g_server.start()) return false;
  BLEAdvertising adv = BLE.getAdvertising();
  adv.addServiceUUID(SVC);
  adv.setScanResponse(true);             // the name goes in the scan response
  return (bool)BLE.startAdvertising();
}

inline uint16_t peerMtu() { return g_connected ? g_server.getPeerMTU(g_conn) : 23; }

inline void setInfo(const char* json) { g_info.setValue((const uint8_t*)json, strlen(json)); }

inline void setStatus(const uint8_t* b, size_t n, bool notify) {
  g_status.setValue(b, n);
  if (notify && g_connected && g_status.isSubscribed(g_conn)) g_status.notify(g_conn);
}

inline SendResult sendData(const uint8_t* b, size_t n) {
  if (!g_connected) return NOT_LISTENING;
  BTStatus s = g_data.notify(g_conn, b, n);
  if (s) return SENT;
  if (s == BTStatus::InvalidState || s == BTStatus::NotConnected) return NOT_LISTENING;
  return BUSY;                           // out of buffers: back off and retry
}

inline void restartAdvertising() { /* advertiseOnDisconnect(true) does it */ }

}  // namespace blelink

#else
// ============================================================================
//  esp32 core 3.x (and 2.x): BLEDevice.h
// ============================================================================
#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLEUtils.h>
#if defined(CONFIG_BLUEDROID_ENABLED)
#include <BLE2902.h>
#endif

namespace blelink {

static BLEServer* g_server = nullptr;
static BLECharacteristic *g_status = nullptr, *g_data = nullptr, *g_control = nullptr,
                         *g_info = nullptr;
static volatile int g_notifyErr = 0;     // set during notify() by DataCallbacks

class ServerCallbacks : public BLEServerCallbacks {
  void onConnect(BLEServer* s) override {
    g_conn = s->getConnId(); g_connected = true; g_evConnect = true;
  }
  void onDisconnect(BLEServer*) override { g_connected = false; g_evDisconnect = true; }
};
class ControlCallbacks : public BLECharacteristicCallbacks {
  void onWrite(BLECharacteristic* c) override {    // BLE task
    auto v = c->getValue();
    if (g_onControl && v.length()) g_onControl((const uint8_t*)v.c_str(), v.length());
  }
};
class DataCallbacks : public BLECharacteristicCallbacks {
  void onStatus(BLECharacteristic*, Status s, uint32_t) override {
    if (s != SUCCESS_NOTIFY && s != SUCCESS_INDICATE) g_notifyErr = (int)s + 1;
  }
};

inline bool begin(const char* name, WriteFn onControl) {
  g_onControl = onControl;
  BLEDevice::init(name);
  BLEDevice::setMTU(247);
  g_server = BLEDevice::createServer();
  g_server->setCallbacks(new ServerCallbacks());
  BLEService* svc = g_server->createService(PPG_SERVICE_UUID);
  g_status = svc->createCharacteristic(PPG_STATUS_UUID,
               BLECharacteristic::PROPERTY_READ | BLECharacteristic::PROPERTY_NOTIFY);
  g_data = svc->createCharacteristic(PPG_DATA_UUID, BLECharacteristic::PROPERTY_NOTIFY);
  g_control = svc->createCharacteristic(PPG_CONTROL_UUID,
               BLECharacteristic::PROPERTY_WRITE | BLECharacteristic::PROPERTY_WRITE_NR);
  g_info = svc->createCharacteristic(PPG_INFO_UUID, BLECharacteristic::PROPERTY_READ);
#if defined(CONFIG_BLUEDROID_ENABLED)
  g_status->addDescriptor(new BLE2902());
  g_data->addDescriptor(new BLE2902());
#endif
  g_control->setCallbacks(new ControlCallbacks());
  g_data->setCallbacks(new DataCallbacks());
  svc->start();
  BLEAdvertising* adv = BLEDevice::getAdvertising();
  adv->addServiceUUID(PPG_SERVICE_UUID);
  adv->setScanResponse(true);            // the name goes in the scan response
  BLEDevice::startAdvertising();
  return true;
}

inline uint16_t peerMtu() { return g_server ? g_server->getPeerMTU(g_conn) : 23; }

inline void setInfo(const char* json) { g_info->setValue(String(json)); }

inline void setStatus(const uint8_t* b, size_t n, bool notify) {
  g_status->setValue((uint8_t*)b, n);
  if (notify && g_connected) g_status->notify();
}

inline SendResult sendData(const uint8_t* b, size_t n) {
  if (!g_connected) return NOT_LISTENING;
  g_notifyErr = 0;
  g_data->setValue((uint8_t*)b, n);
  g_data->notify();
  if (!g_notifyErr) return SENT;
  int s = g_notifyErr - 1;
  if (s == BLECharacteristicCallbacks::ERROR_NO_SUBSCRIBER ||
      s == BLECharacteristicCallbacks::ERROR_NOTIFY_DISABLED ||
      s == BLECharacteristicCallbacks::ERROR_NO_CLIENT) return NOT_LISTENING;
  return BUSY;
}

inline void restartAdvertising() { delay(50); BLEDevice::startAdvertising(); }

}  // namespace blelink
#endif