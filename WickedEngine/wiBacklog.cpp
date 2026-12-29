#include "wiBacklog.h"
#include "wiMath.h"
#include "wiResourceManager.h"
#include "wiTextureHelper.h"
#include "wiFont.h"
#include "wiSpriteFont.h"
#include "wiImage.h"
#include "wiLua.h"
#include "wiInput.h"
#include "wiPlatform.h"
#include "wiHelper.h"
#include "wiGUI.h"
#include "wiTimer.h"

#include <algorithm>
#include <mutex>
#include <deque>
#include <limits>
#include <iostream>
#include <thread>
#include <condition_variable>
#include <atomic>
#include <fstream>
#include <chrono>

using namespace wi::graphics;

namespace wi::backlog
{
	bool enabled = false;
	bool was_ever_enabled = enabled;
	const float speed = 4000.0f;
	const size_t deleteFromLine = 500; // Only limits in-memory display buffer, not file
	float pos = 5;
	int historyPos = 0;
	wi::font::Params font_params;
	wi::Color backgroundColor = wi::Color(17, 30, 43, 255);
	Texture backgroundTex;
	wi::gui::TextInputField inputField;
	wi::gui::Button toggleButton;
	wi::gui::GUI GUI;
	wi::gui::ScrollBar scrollbar;
	float autoscroll = 0; // automatic scroll behaviour while backlog is not really updated with a proper scrollbar (init screen, shader compile, etc) the text should still scroll

	bool locked = false;
	bool blockLuaExec = false;
	LogLevel logLevel = LogLevel::Default;

	std::deque<LogEntry> history;
	std::mutex historyLock;
	std::string logfile_path = "";

	struct AsyncWriter
	{
		std::thread writerThread;
		std::mutex queueMutex;
		std::condition_variable queueEntriesCondition;
		std::deque<std::string> writeQueue;
		std::atomic<bool> running{ false };
		std::atomic<bool> initialized{ false };
		std::atomic<uint32_t> autoFlushInterval{ 1000 };
		wi::Timer lastFlushTimer;
		std::ofstream logFileStream;
		std::string currentLogFilePath;
		std::deque<std::string> writing; // entries taken from the queue, being written
		std::mutex streamMutex; // guards the file stream, and is held from taking entries until they are written, so they are written once and in order whichever thread does it. Locked before queueMutex

		void Start(const std::string& filepath)
		{
			std::scoped_lock lock(streamMutex);
			if (initialized.load())
			{
				return;
			}

			currentLogFilePath = filepath;
			running = true;
			lastFlushTimer.record();

			logFileStream.open(filepath, std::ios::binary | std::ios::trunc);
			if (!logFileStream.is_open())
			{
				wi::helper::DebugOut("Failed to open log file: " + filepath + "\n", wi::helper::DebugLevel::Error);
			}

			writerThread = std::thread([this]() {
				WriterLoop();
			});
			initialized = true;
		}

		void Stop()
		{
			if (!initialized.load())
			{
				return;
			}

			running = false;
			queueEntriesCondition.notify_all();

			if (writerThread.joinable())
			{
				writerThread.join();
			}

			// Final flush of any remaining entries
			std::scoped_lock lock(streamMutex);
			FlushQueue_locked();

			if (logFileStream.is_open())
			{
				logFileStream.flush();
				logFileStream.close();
			}

			initialized = false;
		}

		void WriterLoop()
		{
			while (running.load())
			{
				{
					// Wait for new entries or timeout for periodic flush
					std::unique_lock lock(queueMutex);
					queueEntriesCondition.wait_for(lock, std::chrono::milliseconds(100), [this]() {
						return !writeQueue.empty() || !running.load();
					});
				}

				std::scoped_lock lock(streamMutex);
				WriteQueue_locked();

				// Check for auto-flush interval
				const auto interval = autoFlushInterval.load();
				if (interval > 0 && lastFlushTimer.elapsed_milliseconds() >= interval)
				{
					if (logFileStream.is_open())
					{
						logFileStream.flush();
					}
					lastFlushTimer.record();
				}
			}
		}

		// Writes every queued entry to the file, streamMutex must be held
		void WriteQueue_locked()
		{
			{
				std::scoped_lock lock(queueMutex);
				std::swap(writing, writeQueue);
			}
			if (logFileStream.is_open())
			{
				for (const auto& entry : writing)
				{
					logFileStream.write(entry.c_str(), entry.length());
				}
			}
			writing.clear();
		}

		void FlushQueue_locked()
		{
			WriteQueue_locked();
			if (logFileStream.is_open())
			{
				logFileStream.flush();
			}
			lastFlushTimer.record();
		}

		void Enqueue(const std::string& text)
		{
			{
				std::scoped_lock lock(queueMutex);
				writeQueue.push_back(text);
			}
			queueEntriesCondition.notify_one();
		}

		void FlushSync()
		{
			std::scoped_lock lock(streamMutex);
			if (!initialized.load())
			{
				return;
			}
			FlushQueue_locked();
		}

		void SetAutoFlushInterval(uint32_t ms)
		{
			autoFlushInterval = ms;
		}

		void UpdateLogFilePath(const std::string& newPath)
		{
			std::scoped_lock lock(streamMutex);

			// Flush and close current file
			FlushQueue_locked();
			if (logFileStream.is_open())
			{
				logFileStream.close();
			}

			// Open new file
			currentLogFilePath = newPath;
			logFileStream.open(newPath, std::ios::binary | std::ios::trunc);
		}
	};

	static AsyncWriter asyncWriter;

	struct InternalState
	{
		// These must have common lifetime and destruction order, so keep them together in a struct:
		std::deque<LogEntry> entries;
		uint64_t posted = 0; // count of every entry ever posted, so the entries held are numbered [posted - entries.size(), posted)
		size_t linebreaks = 0; // count of the line breaks in the entries held
		bool refitscroll = false;
		LogLevel unseen = LogLevel::None;
		std::mutex entriesLock; // guards all of the above, entries are posted from any thread

		InternalState() = default;
		~InternalState()
		{
			asyncWriter.Stop();
		}

		InternalState(const InternalState&) = delete;
		InternalState& operator=(const InternalState&) = delete;
		InternalState(InternalState&&) = delete;
		InternalState& operator=(InternalState&&) = delete;

		std::string getText()
		{
			std::scoped_lock lck(entriesLock);
			std::string retval;
			_forEachLogEntry_unsafe([&](auto&& entry) {retval += entry.text;});
			return retval;
		}
		// The height of getText() without wrapping, the same as wi::font::TextHeight() gives, but without laying out the text
		//	entriesLock must be held
		float GetTextHeight_locked() const
		{
			if (entries.empty())
			{
				return 0;
			}
			return float(linebreaks + 1) * (float(font_params.size) + font_params.spacingY);
		}
		void _forEachLogEntry_unsafe(const std::function<void(const LogEntry&)>& cb) const
		{
			for (auto& entry : entries)
			{
				cb(entry);
			}
		}
	} internal_state;

	// The entries as they are laid out on screen, used only by the thread that draws.
	//	An entry is copied and measured once, when it is first drawn after being posted, and a frame then
	//	draws only the entries that are on screen.
	struct DisplayState
	{
		struct Line
		{
			LogEntry entry;
			double top = 0; // distance from the top of the first line ever measured, only differences are meaningful
		};
		std::deque<Line> lines; // numbered as the entries are (see InternalState::posted), [taken - lines.size(), taken)
		uint64_t taken = 0;
		double bottom = 0; // where the next line begins

		// What the lines were measured with:
		float h_wrap = -1;
		int size = 0;
		float spacingY = 0;
		uint32_t atlas_version = 0;

		// Matches the lines to the entries held. params.cursor must be at the origin
		//	internal_state.entriesLock must be held, so nothing that could post may be called here
		void Take_locked()
		{
			const uint64_t first = internal_state.posted - internal_state.entries.size();
			while (!lines.empty() && taken - lines.size() < first)
			{
				lines.pop_front();
			}
			for (taken = std::max(taken, first); taken < internal_state.posted; ++taken)
			{
				lines.emplace_back().entry = internal_state.entries[size_t(taken - first)];
			}
		}

		// Measures the lines numbered from first_new, or all of them if the layout itself changed
		void Measure(const wi::font::Params& params, uint64_t first_new)
		{
			const uint32_t current_atlas_version = wi::font::GetAtlasVersion();
			if (h_wrap != params.h_wrap || size != params.size || spacingY != params.spacingY || atlas_version != current_atlas_version)
			{
				h_wrap = params.h_wrap;
				size = params.size;
				spacingY = params.spacingY;
				atlas_version = current_atlas_version;
				first_new = 0;
			}
			const uint64_t first = taken - lines.size();
			for (size_t i = size_t(std::max(first, first_new) - first); i < lines.size(); ++i)
			{
				lines[i].top = bottom;
				bottom += wi::font::TextCursor(lines[i].entry.text, params).position.y;
			}
		}
	} display_state;

	void Flush()
	{
		asyncWriter.FlushSync();
	}

	void SetAutoFlushInterval(uint32_t milliseconds)
	{
		asyncWriter.SetAutoFlushInterval(milliseconds);
	}

	void Toggle()
	{
		enabled = !enabled;
		was_ever_enabled = true;
	}
	void Scroll(float direction)
	{
		scrollbar.Scroll(direction);
		autoscroll += direction;
	}
	void Update(const wi::Canvas& canvas, float dt)
	{
		if (!locked)
		{
			if (wi::input::Press(wi::input::KEYBOARD_BUTTON_HOME))
			{
				Toggle();
			}

			if (isActive())
			{

				if (wi::input::Press(wi::input::KEYBOARD_BUTTON_UP))
				{
					historyPrev();
				}
				if (wi::input::Press(wi::input::KEYBOARD_BUTTON_DOWN))
				{
					historyNext();
				}
				if (wi::input::Down(wi::input::KEYBOARD_BUTTON_PAGEUP))
				{
					Scroll(1000.0f * dt);
				}
				if (wi::input::Down(wi::input::KEYBOARD_BUTTON_PAGEDOWN))
				{
					Scroll(-1000.0f * dt);
				}

				Scroll(wi::input::GetPointer().z * 20);

				static bool created = false;
				if (!created)
				{
					created = true;
					inputField.Create("");
					inputField.SetCancelInputEnabled(false);
					inputField.OnInputAccepted([](const wi::gui::EventArgs& args) {
						historyPos = 0;
						post(args.sValue);
						LogEntry entry;
						entry.text = args.sValue;
						entry.level = LogLevel::Default;
						{
							std::scoped_lock lock(historyLock);
							history.push_back(entry);
							if (history.size() > deleteFromLine)
							{
								history.pop_front();
							}
						}
						if (!blockLuaExec)
						{
							wi::lua::RunText(args.sValue);
						}
						else
						{
							post("Lua execution is disabled", LogLevel::Error);
						}
						inputField.SetText("");
					});
					const wi::Color theme_color_idle = wi::Color(30, 40, 60, 200);
					const wi::Color theme_color_focus = wi::Color(70, 150, 170, 220);
					const wi::Color theme_color_active = wi::Color::White();
					const wi::Color theme_color_deactivating = wi::Color::lerp(theme_color_focus, wi::Color::White(), 0.5f);
					const wi::Color shadow_color = wi::Color(80, 140, 180, 100);
					const wi::Color font_color = wi::Color(160, 240, 250, 255);
					inputField.SetColor(theme_color_idle); // all states the same, it's gonna be always active anyway
					inputField.font.params.color = wi::Color(160, 240, 250, 255);
					inputField.font.params.shadowColor = wi::Color::Transparent();

					toggleButton.Create("V");
					toggleButton.OnClick([](const wi::gui::EventArgs& args) {
						Toggle();
						});
					toggleButton.SetColor(theme_color_idle, wi::gui::IDLE);
					toggleButton.SetColor(theme_color_focus, wi::gui::FOCUS);
					toggleButton.SetColor(theme_color_active, wi::gui::ACTIVE);
					toggleButton.SetColor(theme_color_deactivating, wi::gui::DEACTIVATING);
					toggleButton.SetShadowRadius(5);
					toggleButton.SetShadowColor(shadow_color);
					toggleButton.font.params.color = font_color;
					toggleButton.font.params.rotation = XM_PI;
					toggleButton.font.params.size = 24;
					toggleButton.font.params.scaling = 3;
					toggleButton.font.params.shadowColor = wi::Color::Transparent();
					for (int i = 0; i < arraysize(toggleButton.sprites); ++i)
					{
						toggleButton.sprites[i].params.enableCornerRounding();
						toggleButton.sprites[i].params.corners_rounding[2].radius = 50;
					}

					scrollbar.SetVertical(true);
					scrollbar.SetColor(theme_color_idle, wi::gui::IDLE);
					scrollbar.SetColor(theme_color_focus, wi::gui::FOCUS);
					scrollbar.SetColor(theme_color_active, wi::gui::ACTIVE);
					scrollbar.SetColor(theme_color_deactivating, wi::gui::DEACTIVATING);
					scrollbar.SetColor(theme_color_focus, wi::gui::WIDGET_ID_SCROLLBAR_KNOB_INACTIVE);
					scrollbar.SetColor(font_color, wi::gui::WIDGET_ID_SCROLLBAR_KNOB_HOVER);
					scrollbar.SetColor(theme_color_active, wi::gui::WIDGET_ID_SCROLLBAR_KNOB_GRABBED);
					scrollbar.SetColor(theme_color_active, wi::gui::WIDGET_ID_SCROLLBAR_KNOB_GRABBED);
					scrollbar.SetShadowRadius(5);
					scrollbar.SetShadowColor(shadow_color);
					for (int i = 0; i < arraysize(scrollbar.sprites); ++i)
					{
						scrollbar.sprites[i].params.enableCornerRounding();
						scrollbar.sprites[i].params.corners_rounding[0].radius = 8;
						scrollbar.sprites[i].params.corners_rounding[1].radius = 8;
						scrollbar.sprites[i].params.corners_rounding[2].radius = 8;
						scrollbar.sprites[i].params.corners_rounding[3].radius = 8;
					}
					for (int i = 0; i < arraysize(scrollbar.sprites_knob); ++i)
					{
						scrollbar.sprites_knob[i].params.enableCornerRounding();
						scrollbar.sprites_knob[i].params.corners_rounding[0].radius = 8;
						scrollbar.sprites_knob[i].params.corners_rounding[1].radius = 8;
						scrollbar.sprites_knob[i].params.corners_rounding[2].radius = 8;
						scrollbar.sprites_knob[i].params.corners_rounding[3].radius = 8;
					}
				}
				if (inputField.GetState() != wi::gui::ACTIVE)
				{
					inputField.SetAsActive();
				}

				float textheight = 0;
				{
					std::scoped_lock lck(internal_state.entriesLock);
					textheight = internal_state.GetTextHeight_locked();
				}
				scrollbar.SetListLength(std::max(textheight, canvas.GetLogicalHeight()));
				autoscroll = 0; // when scrollbar active then no autoscroll
			}
			else
			{
				inputField.Deactivate();
			}
		}

		if (enabled)
		{
			pos += speed * dt;
		}
		else
		{
			pos -= speed * dt;
		}
		pos = wi::math::Clamp(pos, -canvas.GetLogicalHeight(), 0);

		inputField.SetSize(XMFLOAT2(canvas.GetLogicalWidth() - 40, 20));
		inputField.SetPos(XMFLOAT2(20, canvas.GetLogicalHeight() - 40 + pos));
		inputField.Update(canvas, dt);

		toggleButton.SetSize(XMFLOAT2(100, 100));
		toggleButton.SetPos(XMFLOAT2(canvas.GetLogicalWidth() - toggleButton.GetSize().x - 20, 20 + pos));
		toggleButton.Update(canvas, dt);

		scrollbar.SetSize(XMFLOAT2(20, canvas.GetLogicalHeight() - 20 - toggleButton.GetSize().y - toggleButton.GetShadowRadius() * 2 - 70));
		scrollbar.SetPos(XMFLOAT2(canvas.GetLogicalWidth() - scrollbar.GetSize().x - 20, toggleButton.GetSize().y + toggleButton.GetShadowRadius() * 2 + 30 + pos));
		scrollbar.Update(canvas, dt);
	}
	void Draw(
		const wi::Canvas& canvas,
		CommandList cmd,
		ColorSpace colorspace
	)
	{
		if (!was_ever_enabled || pos <= -canvas.GetLogicalHeight())
		{
			return;
		}

		GraphicsDevice* device = GetDevice();
		device->EventBegin("Backlog", cmd);

		wi::image::Params fx = wi::image::Params((float)canvas.GetLogicalWidth(), (float)canvas.GetLogicalHeight());
		fx.pos = XMFLOAT3(0, pos, 0);
		fx.opacity = wi::math::Lerp(0.9f, 0, saturate(-pos / canvas.GetLogicalHeight()));
		if (colorspace != ColorSpace::SRGB)
		{
			fx.enableLinearOutputMapping(9);
		}
		fx.color = backgroundColor;
		wi::image::Draw(backgroundTex.IsValid() ? &backgroundTex : nullptr, fx, cmd);

		wi::image::Params inputbg;
		inputbg.color = wi::Color(80, 140, 180, 200);
		inputbg.pos = inputField.translation;
		inputbg.pos.x -= 8;
		inputbg.pos.y -= 8;
		inputbg.siz = inputField.GetSize();
		inputbg.siz.x += 16;
		inputbg.siz.y += 16;
		inputbg.enableCornerRounding();
		inputbg.corners_rounding[0].radius = 10;
		inputbg.corners_rounding[1].radius = 10;
		inputbg.corners_rounding[2].radius = 10;
		inputbg.corners_rounding[3].radius = 10;
		if (colorspace != ColorSpace::SRGB)
		{
			inputbg.enableLinearOutputMapping(9);
		}
		wi::image::Draw(nullptr, inputbg, cmd);

		if (colorspace != ColorSpace::SRGB)
		{
			inputField.sprites[inputField.GetState()].params.enableLinearOutputMapping(9);
			inputField.font.params.enableLinearOutputMapping(9);
			toggleButton.sprites[toggleButton.GetState()].params.enableLinearOutputMapping(9);
			toggleButton.font.params.enableLinearOutputMapping(9);
			scrollbar.sprites[scrollbar.GetState()].params.enableLinearOutputMapping(9);
		}
		inputField.Render(canvas, cmd);

		wi::graphics::Rect rect;
		rect.left = 0;
		rect.right = (int32_t)canvas.GetPhysicalWidth();
		rect.top = 0;
		rect.bottom = (int32_t)canvas.GetPhysicalHeight();
		device->BindScissorRects(1, &rect, cmd);

		scrollbar.Render(canvas, cmd);

		toggleButton.Render(canvas, cmd);

		rect.bottom = int32_t(canvas.LogicalToPhysical(inputField.GetPos().y - 15));
		device->BindScissorRects(1, &rect, cmd);

		DrawOutputText(canvas, cmd, colorspace);

		rect.left = 0;
		rect.right = std::numeric_limits<int>::max();
		rect.top = 0;
		rect.bottom = std::numeric_limits<int>::max();
		device->BindScissorRects(1, &rect, cmd);
		device->EventEnd(cmd);
	}

	void DrawOutputText(
		const wi::Canvas& canvas,
		CommandList cmd,
		ColorSpace colorspace
	)
	{
		wi::font::SetCanvas(canvas); // always set here as it can be called from outside...
		wi::font::Params params = font_params;
		params.cursor = {};

		bool refitscroll = false;
		float textheight = 0;
		const uint64_t first_new = display_state.taken;
		{
			// Only copy here, because drawing text while locking is not safe because an error inside might try to lock again!
			std::scoped_lock lck(internal_state.entriesLock);
			display_state.Take_locked();
			textheight = internal_state.GetTextHeight_locked();
			std::swap(refitscroll, internal_state.refitscroll);
			internal_state.unseen = LogLevel::None;
		}

		if (refitscroll)
		{
			const float limit = canvas.GetLogicalHeight() - 50;
			if (scrollbar.GetOffset() + textheight > limit)
			{
				scrollbar.SetOffset(limit - scrollbar.GetOffset() + textheight);
			}
			if (autoscroll + textheight > limit)
			{
				autoscroll = limit - textheight;
			}
		}
		params.posX = 5;
		params.posY = pos + scrollbar.GetOffset() + autoscroll;
		params.h_wrap = canvas.GetLogicalWidth() - params.posX;
		if (colorspace != ColorSpace::SRGB)
		{
			params.enableLinearOutputMapping(9);
		}

		display_state.Measure(params, first_new);

		const std::deque<DisplayState::Line>& lines = display_state.lines;
		if (lines.empty())
		{
			return;
		}

		// Begin with the last line whose top is not below the top of the screen (one row earlier, as glyphs are padded),
		//	and end with the last one that begins above the bottom of the screen:
		const double origin = lines.front().top;
		const double screen_top = origin - params.posY - params.size;
		auto it = std::upper_bound(lines.begin(), lines.end(), screen_top, [](double y, const DisplayState::Line& line) { return y < line.top; });
		if (it != lines.begin())
		{
			--it;
		}
		params.cursor.position.y = float(it->top - origin);

		for (; it != lines.end() && params.posY + params.cursor.position.y < canvas.GetLogicalHeight(); ++it)
		{
			switch (it->entry.level)
			{
			case LogLevel::Warning:
				params.color = wi::Color::Warning();
				break;
			case LogLevel::Error:
				params.color = wi::Color::Error();
				break;
			case LogLevel::Success:
				params.color = wi::Color::Success();
				break;
			default:
				params.color = font_params.color;
				break;
			}
			params.cursor = wi::font::Draw(it->entry.text, params, cmd);
		}
	}

	std::string getText()
	{
		return internal_state.getText();
	}
	// You generally don't want to use this. See notes in header
	void _forEachLogEntry_unsafe(const std::function<void(const LogEntry&)>& cb)
	{
		internal_state._forEachLogEntry_unsafe(cb);
	}
	void clear()
	{
		std::scoped_lock lck(internal_state.entriesLock);
		internal_state.entries.clear();
		internal_state.linebreaks = 0;
		scrollbar.SetOffset(0);
	}
	void post(const char* input, LogLevel level)
	{
		if (logLevel > level)
		{
			return;
		}

		// Initialize async writer on first log
		if (!asyncWriter.initialized.load())
		{
			asyncWriter.Start(GetLogFile());
		}

		std::string str;
		switch (level)
		{
		default:
		case LogLevel::Default:
			str = "";
			break;
		case LogLevel::Warning:
			str = "[Warning] ";
			break;
		case LogLevel::Error:
			str = "[Error] ";
			break;
		}
		str += input;
		str += '\n';
		LogEntry entry;
		entry.text = str;
		entry.level = level;

		// Add to in-memory display buffer
		{
			auto count_linebreaks = [](const std::string& text) { return (size_t)std::count(text.begin(), text.end(), '\n'); };
			std::scoped_lock lck(internal_state.entriesLock);
			internal_state.entries.push_back(entry);
			internal_state.posted++;
			internal_state.linebreaks += count_linebreaks(entry.text);
			if (internal_state.entries.size() > deleteFromLine)
			{
				internal_state.linebreaks -= count_linebreaks(internal_state.entries.front().text);
				internal_state.entries.pop_front();
			}
			internal_state.refitscroll = true;
			internal_state.unseen = std::max(internal_state.unseen, level);
		}

		// Enqueue for async file writing
		asyncWriter.Enqueue(str);

		switch (level)
		{
		default:
		case LogLevel::Default:
			wi::helper::DebugOut(str, wi::helper::DebugLevel::Normal);
			break;
		case LogLevel::Warning:
			wi::helper::DebugOut(str, wi::helper::DebugLevel::Warning);
			break;
		case LogLevel::Error:
			wi::helper::DebugOut(str, wi::helper::DebugLevel::Error);
			break;
		}

		// Force an immediate flush on errors to prevent potential data loss
		//	in case the application is about to crash
		if (level >= LogLevel::Error)
		{
			asyncWriter.FlushSync();
		}
	}

	void post(const std::string& input, LogLevel level)
	{
		post(input.c_str(), level);
	}

	void historyPrev()
	{
		std::scoped_lock lock(historyLock);
		if (!history.empty())
		{
			inputField.SetText(history[history.size() - 1 - historyPos].text);
			inputField.SetAsActive();
			if ((size_t)historyPos < history.size() - 1)
			{
				historyPos++;
			}
		}
	}
	void historyNext()
	{
		std::scoped_lock lock(historyLock);
		if (!history.empty())
		{
			if (historyPos > 0)
			{
				historyPos--;
			}
			inputField.SetText(history[history.size() - 1 - historyPos].text);
			inputField.SetAsActive();
		}
	}

	void setBackground(Texture* texture)
	{
		backgroundTex = *texture;
	}
	void setBackgroundColor(wi::Color color)
	{
		backgroundColor = color;
	}
	void setFontSize(int value)
	{
		font_params.size = value;
	}
	void setFontRowspacing(float value)
	{
		font_params.spacingY = value;
	}
	void setFontColor(wi::Color color)
	{
		font_params.color = color;
	}

	bool isActive() { return enabled; }

	void Lock()
	{
		locked = true;
		enabled = false;
	}
	void Unlock()
	{
		locked = false;
	}

	void BlockLuaExecution()
	{
		blockLuaExec = true;
	}
	void UnblockLuaExecution()
	{
		blockLuaExec = false;
	}

	void SetLogLevel(LogLevel newLevel)
	{
		logLevel = newLevel;
	}

	LogLevel GetUnseenLogLevelMax()
	{
		std::scoped_lock lck(internal_state.entriesLock);
		return internal_state.unseen;
	}

	void SetLogFile(const std::string& path)
	{
		logfile_path = path;
		if (asyncWriter.initialized.load())
		{
			asyncWriter.UpdateLogFilePath(GetLogFile());
		}
	}

	void GetLogFile(std::string& path)
	{
		if (!logfile_path.empty())
		{
			path = logfile_path;
		}
	}

	std::string GetLogFile()
	{
		if (logfile_path.empty() || !wi::helper::DirectoryExists(wi::helper::GetDirectoryFromPath(logfile_path)))
		{
			return wi::helper::GetCurrentPath() + "/log.txt";
		}
		return logfile_path;
	}
}
