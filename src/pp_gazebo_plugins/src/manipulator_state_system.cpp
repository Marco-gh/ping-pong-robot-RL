#include <mutex>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <rclcpp/executors/single_threaded_executor.hpp>
#include <std_srvs/srv/trigger.hpp>

#include <gz/plugin/Register.hh>
#include <gz/sim/System.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/Joint.hh>
#include <gz/sim/EntityComponentManager.hh>


namespace pp_gazebo_plugins
{

class ManipulatorStateSystem:
  public gz::sim::System,
  public gz::sim::ISystemConfigure,
  public gz::sim::ISystemPreUpdate
{
public:
  ManipulatorStateSystem() = default;

  void Configure(
    const gz::sim::Entity &_entity,
    const std::shared_ptr<const sdf::Element> &_sdf,
    gz::sim::EntityComponentManager &_ecm,
    gz::sim::EventManager &) override
  {
    this->model = gz::sim::Model(_entity);

    if (!this->model.Valid(_ecm))
    {
      gzerr << "[ManipulatorStateSystem] Plugin must be attached to a model.\n";
      return;
    }

    this->serviceName = "/manipulator/reset_home";
    if (_sdf->HasElement("service_name"))
    {
      this->serviceName = _sdf->Get<std::string>("service_name");
    }

    this->jointNames = {
      "waist_joint",
      "shoulder_joint",
      "elbow_joint",
      "x_wrist_joint",
      "y_wrist_joint",
      "z_wrist_joint",
    };
    this->homePositions = {0.0, -0.5, 1.8, 0.0, 0.0, -3.14};

    for (const auto &jointName : this->jointNames)
    {
      auto jointEntity = this->model.JointByName(_ecm, jointName);
      if (jointEntity == gz::sim::kNullEntity)
      {
        gzerr << "[ManipulatorStateSystem] Joint not found: "
              << jointName << "\n";
        return;
      }

      gz::sim::Joint joint(jointEntity);
      joint.EnablePositionCheck(_ecm, true);
      joint.EnableVelocityCheck(_ecm, true);
      this->joints.push_back(joint);
    }

    if (!rclcpp::ok())
    {
      int argc = 0;
      char **argv = nullptr;
      rclcpp::init(argc, argv);
      this->ownsRclcpp = true;
    }

    this->rosNode = std::make_shared<rclcpp::Node>("manipulator_state_system");

    this->service =
      this->rosNode->create_service<std_srvs::srv::Trigger>(
        this->serviceName,
        std::bind(
          &ManipulatorStateSystem::OnResetHome,
          this,
          std::placeholders::_1,
          std::placeholders::_2
        )
      );

    this->executor =
      std::make_shared<rclcpp::executors::SingleThreadedExecutor>();

    this->executor->add_node(this->rosNode);

    this->spinThread = std::thread(
      [this]()
      {
        this->executor->spin();
      }
    );

    gzmsg << "[ManipulatorStateSystem] Ready. Service: "
          << this->serviceName << "\n";
  }

  ~ManipulatorStateSystem() override
  {
    if (this->executor)
    {
      this->executor->cancel();
    }

    if (this->spinThread.joinable())
    {
      this->spinThread.join();
    }

    if (this->executor && this->rosNode)
    {
      this->executor->remove_node(this->rosNode);
    }

    this->service.reset();
    this->rosNode.reset();
    this->executor.reset();

    if (this->ownsRclcpp && rclcpp::ok())
    {
      rclcpp::shutdown();
    }
  }

  void PreUpdate(
    const gz::sim::UpdateInfo &,
    gz::sim::EntityComponentManager &_ecm) override
  {
    bool shouldReset = false;

    {
      std::lock_guard<std::mutex> lock(this->mutex);
      shouldReset = this->resetRequested;
      this->resetRequested = false;
    }

    if (!shouldReset)
    {
      return;
    }

    for (std::size_t i = 0; i < this->joints.size(); ++i)
    {
      this->joints[i].ResetPosition(_ecm, {this->homePositions[i]});
      this->joints[i].ResetVelocity(_ecm, {0.0});
    }

    gzmsg << "[ManipulatorStateSystem] HOME reset applied.\n";
  }

private:
  void OnResetHome(
    const std::shared_ptr<std_srvs::srv::Trigger::Request>,
    std::shared_ptr<std_srvs::srv::Trigger::Response> response)
  {
    {
      std::lock_guard<std::mutex> lock(this->mutex);
      this->resetRequested = true;
    }

    response->success = true;
    response->message = "Manipulator HOME reset queued.";
  }

private:
  gz::sim::Model model{gz::sim::kNullEntity};
  std::vector<gz::sim::Joint> joints;

  std::string serviceName;
  std::vector<std::string> jointNames;
  std::vector<double> homePositions;

  std::shared_ptr<rclcpp::Node> rosNode;
  std::shared_ptr<rclcpp::executors::SingleThreadedExecutor> executor;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr service;
  std::thread spinThread;

  bool ownsRclcpp{false};
  std::mutex mutex;
  bool resetRequested{false};
};

}  // namespace pp_gazebo_plugins


GZ_ADD_PLUGIN(
  pp_gazebo_plugins::ManipulatorStateSystem,
  gz::sim::System,
  pp_gazebo_plugins::ManipulatorStateSystem::ISystemConfigure,
  pp_gazebo_plugins::ManipulatorStateSystem::ISystemPreUpdate
)

GZ_ADD_PLUGIN_ALIAS(
  pp_gazebo_plugins::ManipulatorStateSystem,
  "pp_gazebo_plugins::ManipulatorStateSystem"
)
