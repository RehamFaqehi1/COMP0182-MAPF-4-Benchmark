#include "ros_video_decoder/decoder.hpp"

#include <mutex>
#include <pluginlib/class_list_macros.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rviz_common/properties/bool_property.hpp>
#include <rviz_common/properties/status_property.hpp>
#include <rviz_common/properties/string_property.hpp>
#include <rviz_default_plugins/displays/image/image_display.hpp>
#include <std_msgs/msg/string.hpp>
#include <utility>

namespace encoded_stream_rviz {
class CameraStream final : public rviz_default_plugins::displays::ImageDisplay {
    Q_OBJECT
    using Packet = ffmpeg_image_transport_msgs::msg::FFMPEGPacket;
    using Image = sensor_msgs::msg::Image;
    using Status = rviz_common::properties::StatusProperty;
    using Observation = std_msgs::msg::String;

  public:
    CameraStream()
        : m_decoder([this](Image::ConstSharedPtr frame) {
              processMessage(std::move(frame));
              setStatus(Status::Ok, "Topic", "Receiving encoded video");
          }) {
        topic_property_->setMessageType(
            QString::fromStdString(rosidl_generator_traits::name<Packet>()));
        topic_property_->setDescription("Encoded video FFMPEGPacket topic to display.");
        qos_profile.best_effort();
        topic_property_->subProp("Reliability Policy")->setValue(QStringLiteral("Best Effort"));
    }

    void onInitialize() override {
        ImageDisplay::onInitialize();
        m_enableAruco = new rviz_common::properties::BoolProperty(
            "Enable ArUco", false, "Draw markers and optionally publish observations.", this);
        m_taskConfig = new rviz_common::properties::StringProperty(
            "Task Config", "", "Optional YAML with the marker dictionary and labels.", this);
        m_observationsTopic = new rviz_common::properties::StringProperty(
            "Observations Topic", "vision/observations", "Leave empty to draw markers only.", this);
        rviz_common::properties::Property* settings[] = {m_enableAruco, m_taskConfig,
                                                         m_observationsTopic};
        for (auto* property : settings) {
            connect(property, &rviz_common::properties::Property::changed, this,
                    &CameraStream::resetAnnotation);
        }
    }

    void update(float wall_dt, float ros_dt) override {
        if (m_subscription && m_enableAruco->getBool() && !m_worker && !m_startFailed) {
            startWorker();
        }

        Image::ConstSharedPtr completed;
        std::string error;
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            completed = std::move(m_completed);
            error = std::exchange(m_workerError, {});
        }
        if (!error.empty()) {
            m_worker.reset();
            m_startFailed = true;
            setStatus(Status::Error, "ArUco", QString::fromStdString(error));
        } else if (completed) {
            ImageDisplay::processMessage(std::move(completed));
        }

        // update texture on the RViz thread
        ImageDisplay::update(wall_dt, ros_dt);
    }

    void reset() override {
        m_decoder.reset();
        resetAnnotation();
        ImageDisplay::reset();
    }

  protected:
    void onEnable() override { subscribe(); }
    void onDisable() override {
        unsubscribe();
        ImageDisplay::reset();
    }

    void subscribe() override {
        if (!isEnabled()) {
            return;
        }

        if (topic_property_->isEmpty()) {
            setStatus(Status::Warn, "Topic", "Select an encoded video topic");
            return;
        }

        try {
            auto node = rviz_ros_node_.lock()->get_raw_node();
            m_subscription = node->create_subscription<Packet>(
                topic_property_->getTopicStd(), qos_profile, [this](Packet::ConstSharedPtr packet) {
                    try {
                        m_decoder.decode(*packet);
                    } catch (const std::invalid_argument& error) {
                        setStatus(Status::Error, "Topic", QString::fromStdString(error.what()));
                    } catch (const std::exception& error) {
                        setStatus(Status::Warn, "Topic", QString::fromStdString(error.what()));
                    }
                });
            setStatus(Status::Warn, "Topic", "Waiting for a keyframe");
        } catch (const std::exception& error) {
            setStatus(Status::Error, "Topic", QString::fromStdString(error.what()));
        }
    }

    void unsubscribe() override {
        m_subscription.reset();
        m_decoder.reset();
        resetAnnotation();
    }

    void processMessage(Image::ConstSharedPtr frame) override {
        if (m_worker) {
            m_worker->submit(std::move(frame));
        } else if (!m_enableAruco->getBool() || m_startFailed) {
            // show the raw frame if annotation is disabled or failed
            ImageDisplay::processMessage(std::move(frame));
        }
    }

  private:
    void resetAnnotation() {
        // join before locking; the final worker callback may need this mutex
        m_worker.reset();
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_completed.reset();
            m_workerError.clear();
        }
        m_startFailed = false;
        deleteStatus("ArUco");
    }

    void startWorker() {
        try {
            auto interface = rviz_ros_node_.lock();
            if (!interface) {
                throw std::runtime_error("RViz ROS node is unavailable");
            }

            auto node = interface->get_raw_node();
            auto topic = m_observationsTopic->getStdString();
            rclcpp::Publisher<Observation>::SharedPtr publisher;
            if (!topic.empty()) {
                publisher = node->create_publisher<Observation>(
                    topic, rclcpp::QoS(1).reliable().durability_volatile());
            }

            m_worker = ros_video_decoder::ArucoWorker::create(
                m_taskConfig->getStdString(), node->get_parameter("use_sim_time").as_bool(),
                {true, bool(publisher)}, node->get_clock(),
                [this, publisher](ros_video_decoder::VisionResult result) {
                    if (result.m_observations) {
                        Observation message;
                        message.data = std::move(*result.m_observations);
                        publisher->publish(message);
                    }

                    if (result.m_image) {
                        std::lock_guard<std::mutex> lock(m_mutex);
                        m_completed = std::move(result.m_image);
                    }
                },
                [this](const std::string& error) {
                    std::lock_guard<std::mutex> lock(m_mutex);
                    m_workerError = error;
                });
            setStatus(Status::Ok, "ArUco", "Ready");
        } catch (const std::exception& error) {
            m_startFailed = true;
            setStatus(Status::Error, "ArUco", QString::fromStdString(error.what()));
        }
    }

    rviz_common::properties::BoolProperty* m_enableAruco = nullptr;
    rviz_common::properties::StringProperty* m_taskConfig = nullptr;
    rviz_common::properties::StringProperty* m_observationsTopic = nullptr;

    std::mutex m_mutex;
    Image::ConstSharedPtr m_completed;
    std::string m_workerError;

    bool m_startFailed = false;
    std::unique_ptr<ros_video_decoder::ArucoWorker> m_worker;

    ros_video_decoder::Decoder m_decoder;
    rclcpp::Subscription<Packet>::SharedPtr m_subscription;
};
} // namespace encoded_stream_rviz

PLUGINLIB_EXPORT_CLASS(encoded_stream_rviz::CameraStream, rviz_common::Display)
#include "aruco_camera_display.moc"
