#include "ros_video_encoder/capture.hpp"

#include <gst/app/gstappsink.h>
#include <algorithm>
#include <memory>
#include <stdexcept>
#include <utility>

namespace ros_video_encoder {
namespace {
void releasePipeline(GstElement* element) {
    gst_element_set_state(element, GST_STATE_NULL);
    gst_object_unref(element);
}

void checkBus(GstBus* bus) {
    std::unique_ptr<GstMessage, decltype(&gst_message_unref)> message(
        gst_bus_pop_filtered(bus, GST_MESSAGE_ERROR), gst_message_unref);
    if (!message) {
        return;
    }

    GError* error = nullptr;
    gchar* debug = nullptr;
    gst_message_parse_error(message.get(), &error, &debug);
    std::string reason = error->message;
    if (debug) {
        reason += " (" + std::string(debug) + ")";
    }

    g_error_free(error);
    g_free(debug);
    throw std::runtime_error("Camera pipeline failed: " + reason);
}
} // namespace

void readPackets(const std::string& description, const std::function<bool()>& running,
                 const std::function<void(std::vector<std::uint8_t>)>& receive,
                 std::chrono::milliseconds timeout) {
    using Clock = std::chrono::steady_clock;
    using namespace std::chrono_literals;
    gst_init(nullptr, nullptr);
    GError* error = nullptr;
    std::unique_ptr<GstElement, decltype(&releasePipeline)> pipeline(
        gst_parse_launch(description.c_str(), &error), releasePipeline);
    if (error) {
        std::string reason = error->message;
        g_error_free(error);
        throw std::runtime_error(reason);
    }

    if (!pipeline || !GST_IS_BIN(pipeline.get())) {
        throw std::runtime_error("Expected a GStreamer pipeline");
    }

    std::unique_ptr<GstElement, decltype(&gst_object_unref)> sink(
        gst_bin_get_by_name(GST_BIN(pipeline.get()), "packets"), gst_object_unref);
    if (!sink || !GST_IS_APP_SINK(sink.get())) {
        throw std::runtime_error("Expected an appsink named packets");
    }

    auto* packets = GST_APP_SINK(sink.get());
    std::unique_ptr<GstBus, decltype(&gst_object_unref)> bus(gst_element_get_bus(pipeline.get()),
                                                             gst_object_unref);
    if (gst_element_set_state(pipeline.get(), GST_STATE_PLAYING) == GST_STATE_CHANGE_FAILURE) {
        checkBus(bus.get());
        throw std::runtime_error("Could not start camera pipeline");
    }

    auto deadline = Clock::now() + timeout;
    while (running()) {
        checkBus(bus.get());
        const auto remaining =
            std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - Clock::now());
        if (remaining <= 0ns) {
            throw std::runtime_error("Timed out waiting for an encoded video packet");
        }

        // short polls keep shutdown responsive during a stream gap
        const auto wait = std::min(remaining, std::chrono::nanoseconds(100ms));
        std::unique_ptr<GstSample, decltype(&gst_sample_unref)> sample(
            gst_app_sink_try_pull_sample(packets, wait.count()), gst_sample_unref);
        if (!sample) {
            if (gst_app_sink_is_eos(packets)) {
                checkBus(bus.get());
                throw std::runtime_error("Camera pipeline reached end of stream");
            }

            continue;
        }

        auto* buffer = gst_sample_get_buffer(sample.get());
        if (!buffer) {
            throw std::runtime_error("Camera sample has no buffer");
        }

        std::vector<std::uint8_t> data(gst_buffer_get_size(buffer));
        if (gst_buffer_extract(buffer, 0, data.data(), data.size()) != data.size()) {
            throw std::runtime_error("Could not read camera buffer");
        }

        receive(std::move(data));
        deadline = Clock::now() + timeout;
    }
}
} // namespace ros_video_encoder
